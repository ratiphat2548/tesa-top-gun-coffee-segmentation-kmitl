# Model assets

No trained weights are included yet. Never use dummy test fixtures as a model.

Planned main assets: selected ClassBoost PT (trial_a_last before regularization/final-refit), matching NCNN FP16 export, config, checksums, and selection/evaluation provenance.

For local use: save PT as weights/best.pt, extract the **complete** NCNN export including metadata into weights/best_ncnn_model, and retain inference_config.json. Verify the export recipe references the same PT hash.

The older S fine-tuned baseline can be an optional comparison release. Initial release does not need every INT8/pruned experiment; the tables explain those choices. If a different checkpoint was actually used in competition, label it separately.

.gitignore excludes binary weights; publish verified assets through Releases after obtaining actual files and confirming applicable source permissions.
