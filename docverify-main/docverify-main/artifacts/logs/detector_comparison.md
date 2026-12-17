# Detector comparison (auto-generated)

Profile: `t4`  |  seg-fix retrain epochs=12 elapsed=5424s  |  wall_s=1785465268

| Model | Image AUC | Image AP | Pixel IoU | Pixel F1 | Params (M) | Train time (s) | Epochs |
|-------|----------:|---------:|----------:|---------:|-----------:|---------------:|-------:|
| baseline_scratch_cnn | 0.6016 | 0.6409 | n/a | n/a | 23.51 | 1268.5 | 7 |
| baseline_pretrained_cnn | 0.3619 | 0.5657 | n/a | n/a | 23.51 | 1153.2 | 9 |
| rgb_only_vit | 0.9687 | 0.9729 | 0.6107 | 0.7246 | 28.66 | 2594.5 | 12 |
| dual_stream | 0.9722 | 0.9780 | 0.6568 | 0.7609 | 43.15 | 2785.7 | 12 |
