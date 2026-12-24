# Modeling

The modeling component follows the pose-only Uni-Sign pathway. Four streams are encoded with ST-GCN blocks for body, left hand, right hand, and face. Their temporal features are projected into the selected T5 encoder. The language model and pose checkpoint are loaded from paths supplied by the user.

This component does not include RGB backbones, private checkpoints, or unreleased pretraining code.
