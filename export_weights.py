#!/usr/bin/env python3
"""Convert pathfollower.h5 (saved by Keras 3 in train.py) into pathfollower.npz,
which drive.py reads with numpy only. Run it where h5py is installed
(e.g. the computer you train on), then copy the .npz to the JetBot.

Usage:  python3 export_weights.py [pathfollower.h5] [pathfollower.npz]
"""
import sys

import h5py
import numpy as np

LAYERS = ['conv2d', 'conv2d_1', 'conv2d_2', 'conv2d_3',
          'dense', 'dense_1', 'dense_2', 'command']

src = sys.argv[1] if len(sys.argv) > 1 else 'pathfollower.h5'
dst = sys.argv[2] if len(sys.argv) > 2 else 'pathfollower.npz'

weights = {}
with h5py.File(src, 'r') as f:
    for name in LAYERS:
        for part in ('kernel', 'bias'):
            path = 'model_weights/%s/%s/%s' % (name, name, part)
            if path not in f:
                sys.exit('Missing %s - was the model built in a fresh Python process?' % path)
            weights[name + '_' + part] = np.array(f[path], dtype=np.float32)

np.savez(dst, **weights)
print('saved', dst, '(%d arrays)' % len(weights))
