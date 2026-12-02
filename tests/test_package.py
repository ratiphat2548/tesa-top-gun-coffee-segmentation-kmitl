import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

REPO = Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('submission_train',REPO/'train.py')
train=importlib.util.module_from_spec(spec);spec.loader.exec_module(train)


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.base=Path(self.temp.name)
        self.project=self.base/'classboost_s_v1'
        self.project.mkdir()
        for name,raw in [('models/baseline.pt',b'baseline fixture, not a model'),
                         ('models/selected.pt',b'selected fixture, not a model'),
                         ('exports/selected/best_ncnn_model/model.ncnn.param',b'fixture-param'),
                         ('exports/selected/best_ncnn_model/model.ncnn.bin',b'fixture-bin')]:
            p=self.project/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
        sha=lambda rel:train.sha256(self.project/rel)
        state={'baseline_sha':sha('models/baseline.pt'),
               'selection':{'chosen':'trial_a_last','selected_sha':sha('models/selected.pt'),'improved':True},
               'deployment_choice':'selected',
               'export_gate':{'deploy_variant':'selected','selected_passed':True},
               'exports':{'selected':'exports/selected/best_ncnn_model'}}
        train.write_json(self.project/'state.json',state)
        train.write_json(self.project/'config.json',{'version':1,'conf':.35,'imgsz':640})
        train.write_json(self.project/'exports/selected/recipe.json',
                         {'pt_sha256':sha('models/selected.pt'),'imgsz':640,'quantize':16})
        model=self.project/state['exports']['selected']
        digest=hashlib.sha256(json.dumps([(str(p.relative_to(model)),train.sha256(p))
                     for p in sorted(model.rglob('*')) if p.is_file()]).encode()).hexdigest()
        for scope in ['new_val','old_val']:
            train.write_json(self.project/'reports/export_selected'/scope/'evaluation.json',
                             {'signature':{'model_sha':digest}})
        self.args=argparse.Namespace(project=str(self.project),output=str(self.base/'out'),expected_chosen='trial_a_last')

    def tearDown(self):
        self.temp.cleanup()

    def test_bundle_keeps_weights_and_all_sources(self):
        before={str(p.relative_to(self.project)):train.sha256(p) for p in self.project.rglob('*') if p.is_file()}
        result=train.bundle_existing(self.args)
        with zipfile.ZipFile(result['path']) as z:
            self.assertIsNone(z.testzip())
            prefix=z.namelist()[0].split('/')[0]+'/'
            self.assertEqual(z.read(prefix+'weights/best.pt'),b'selected fixture, not a model')
            provenance=json.loads(z.read(prefix+'provenance.json'))
            self.assertFalse(provenance['retrained_during_packaging'])
            self.assertFalse(provenance['exported_during_packaging'])
            self.assertEqual(provenance['target'],'Raspberry Pi 5')
            sums=json.loads(z.read(prefix+'checksums.json'))
            for name,digest in sums.items():
                self.assertEqual(hashlib.sha256(z.read(prefix+name)).hexdigest(),digest,name)
            self.assertIn(prefix+'coffee_classboost/core.py',z.namelist())
            self.assertNotIn("('Parchment' if",z.read(prefix+'infer.py').decode())
            self.assertIn("('Parchment' if",z.read(prefix+'pi/infer.py').decode())
        self.assertEqual(before,{str(p.relative_to(self.project)):train.sha256(p) for p in self.project.rglob('*') if p.is_file()})

    def test_wrong_chosen_rejected(self):
        self.args.expected_chosen='trial_b_best'
        with self.assertRaisesRegex(ValueError,'Expected trial_b_best'):
            train.bundle_existing(self.args)
        self.assertFalse(Path(self.args.output).exists())

    def test_regularization_candidate_rejected(self):
        state=train.read_json(self.project/'state.json');state['selection']['chosen']='reg_freeze_unfrozen_last'
        train.write_json(self.project/'state.json',state)
        with self.assertRaisesRegex(ValueError,'pre-regularization'):
            train.bundle_existing(self.args)

    def test_modified_pt_rejected(self):
        (self.project/'models/selected.pt').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Selected PT checksum'):
            train.bundle_existing(self.args)

    def test_modified_ncnn_rejected(self):
        (self.project/'exports/selected/best_ncnn_model/model.ncnn.bin').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'NCNN files differ'):
            train.bundle_existing(self.args)

    def test_nested_output_rejected(self):
        self.args.output=str(self.project/'submission')
        with self.assertRaisesRegex(ValueError,'outside'):
            train.bundle_existing(self.args)

    def test_unsafe_state_export_path_rejected(self):
        state=train.read_json(self.project/'state.json');state['exports']['selected']='../other'
        train.write_json(self.project/'state.json',state)
        with self.assertRaisesRegex(ValueError,'Unsafe project path'):
            train.bundle_existing(self.args)

    def test_bundle_cli_without_ml_dependencies(self):
        run=subprocess.run([sys.executable,str(REPO/'train.py'),'bundle-existing','--project',str(self.project),
                            '--expected-chosen','trial_a_last','--output',self.args.output],capture_output=True,text=True)
        self.assertEqual(run.returncode,0,run.stderr)
        result=json.loads(run.stdout)
        self.assertTrue(Path(result['path']).is_file())


if __name__ == '__main__':
    unittest.main(verbosity=2)
