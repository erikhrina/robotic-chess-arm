import tensorflow as tf
from pathlib import Path

models = [
    (
        "Model/Model_Training/Models/chess_128f_10b_10M/chess_128f_10b_10M_best_model.keras",
        "Model/Model_Training/Models/chess_128f_10b_10M/savedmodel_linux_export",
    )
]
for src, out_dir in models:
    src = Path(src)
    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    m = tf.keras.models.load_model(str(src), compile=False)
    m.export(str(out_dir))  # Keras 3 supported, no HDF5
    print("Exported:", out_dir.resolve())
