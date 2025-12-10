import os
import traceback
import tensorflow as tf
from asl_detector import Config

print('Using Python executable:', os.sys.executable)
print('Model path:', Config.MODEL_PATH)
print('Model exists:', os.path.exists(Config.MODEL_PATH))
print('Num labels in Config:', len(Config.LABELS))

try:
    model = tf.keras.models.load_model(Config.MODEL_PATH, compile=False)
    print('\nModel loaded successfully')
    try:
        print('Model output_shape:', getattr(model, 'output_shape', 'N/A'))
    except Exception as e:
        print('Could not get model.output_shape:', e)
    try:
        last = model.layers[-1]
        units = getattr(last, 'units', None)
        print('Last layer type:', type(last).__name__)
        print('Last layer units attribute:', units)
    except Exception as e:
        print('Could not inspect last layer:', e)
    # Show layer count
    print('Number of layers:', len(model.layers))

except Exception as e:
    print('\nError loading model:')
    traceback.print_exc()
