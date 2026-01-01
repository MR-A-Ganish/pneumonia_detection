import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import itertools
from sklearn.metrics import classification_report, confusion_matrix
from pathlib import Path
from typing import Dict, Tuple, overlay  


plt.switch_backend("agg") # headless savefig




def set_global_seed(seed: int = 42):
	import os, random
	os.environ["PYTHONHASHSEED"] = str(seed)
	tf.random.set_seed(seed)
	np.random.seed(seed)
	random.seed(seed)




def compute_class_weights(ds: tf.data.Dataset) -> Dict[int, float]:
	# Count samples per class from a tf.data dataset yielding (images, labels)
	counts = {0: 0, 1: 0}
	for _, y in ds.unbatch():
		lab = int(y.numpy()) if y.shape == () else int(tf.argmax(y, axis=-1).numpy())
		counts[lab] += 1
	total = sum(counts.values())
	class_weights = {cls: total / (2 * cnt) for cls, cnt in counts.items()}
	return class_weights




def plot_history(history: tf.keras.callbacks.History, out_path: Path):
	hist = history.history
	for metric in ["loss", "accuracy", "auc"]:
		if metric in hist:
			plt.figure()
			plt.plot(hist[metric], label=f"train_{metric}")
			val_key = f"val_{metric}"
			if val_key in hist:
				plt.plot(hist[val_key], label=f"val_{metric}")
			plt.xlabel("Epoch")
			plt.ylabel(metric)
			plt.legend()
			plt.title(f"Training history — {metric}")
			plt.tight_layout()
			plt.savefig(out_path.with_name(f"history_{metric}.png"), dpi=160)
			plt.close()




def save_confusion_matrix(y_true, y_pred, class_names, out_path: Path):
	cm = confusion_matrix(y_true, y_pred)
	plt.figure(figsize=(5,4))
	plt.imshow(cm, interpolation='nearest')
	plt.title('Confusion Matrix')
	plt.colorbar()
	return overlay    