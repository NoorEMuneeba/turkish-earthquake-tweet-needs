# TensorBoard logs

Open with `tensorboard --logdir logs`. Each file is one run:

| Event file | Run |
|---|---|
| events.out.tfevents.1798619286.ad808085ce8c.2739.0 | B0_lr3e-05_s42 (learning-rate selection) |
| events.out.tfevents.1798620254.ad808085ce8c.2739.1 | B0_lr5e-05_s42 (selected checkpoint) |
| events.out.tfevents.1798621489.ad808085ce8c.2739.2 | B0_lr5e-05_s13 |
| events.out.tfevents.1798622339.ad808085ce8c.2739.3 | B0_lr5e-05_s2026 |
| events.out.tfevents.1798623317.ad808085ce8c.2739.4 | E1src_s13 (English HumAID stage) |
| events.out.tfevents.1798623827.ad808085ce8c.2739.5 | E1_lr5e-05_s13 |
| events.out.tfevents.1798624484.ad808085ce8c.2739.6 | E1src_s42 (English HumAID stage) |
| events.out.tfevents.1798625020.ad808085ce8c.2739.7 | E1_lr5e-05_s42 |
| events.out.tfevents.1798626010.ad808085ce8c.2739.8 | E1src_s2026 (English HumAID stage) |
| events.out.tfevents.1798626571.ad808085ce8c.2739.9 | E1_lr5e-05_s2026 |

Logged values: `epoch/train_loss`, `epoch/val_loss`, `epoch/val_macro_f1`, `train/loss_step`, `train/lr`. The logs of the low-resource runs (`LR100_*`, `LR500_*`) are produced in the Colab project folder (`runs/`) when section 17b is run; their final metrics are in `results/lowres_*.csv`.
