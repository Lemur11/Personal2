from PIL import Image, ImageEnhance
import random
import numpy as np

"""
[ a b c
  d e f
  0 0 1 ]
-> 
x' = a*x + b*y + c
y' = d*x + e*y + f

Image.transform(size, type, (a,b,c,d,e,f))
"""


def expand_mnist(data, scale_factor):
    """
    Options: Scale - (0.8, 1.1), Rotate - (-13, 13), Translate - (-4, 4), Sharpness - (1, 10)
    """
    new_data = []
    for idx, (image, label) in enumerate(data):
        if idx % 5000 == 0:
            print(f"Expanding {idx} / {len(data)}")
        img = Image.fromarray(image, mode='L')
        new_data.append((image, label))
        for _ in range(scale_factor - 1):
            image_scale = random.uniform(0.8, 1.1)
            x_transform = random.uniform(-4, 4)
            y_transform = random.uniform(-4, 4)
            image_rotate = random.uniform(-13, 13)
            sharpness_factor = random.uniform(1, 10)
            transform_matrix = (image_scale, 0, x_transform,
                                0, image_scale, y_transform)
            new_data.append((np.array(
                ImageEnhance.Sharpness(
                    img.transform((28, 28), Image.Transform.AFFINE, transform_matrix, resample=Image.Resampling.BILINEAR
                                  ).rotate(image_rotate, resample=Image.Resampling.BILINEAR)).enhance(sharpness_factor)
            ), label))
    print(f"Expanding {len(data)} / {len(data)}")
    return new_data
