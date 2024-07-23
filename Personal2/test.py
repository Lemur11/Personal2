import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance
from neural_net2 import display_images
from neural_net4 import use


def custom_im():
    img = Image.open("7_drawn copy.png")
    new_i = img.resize((28, 28)).convert('L')
    img_l = []
    for x in range(28):
        for y in range(28):
            img_l.append(255 - new_i.getpixel((y, x)))
    data = (np.array(img_l).reshape(1, 1, 28, 28) / 255).astype(np.float32)  # .reshape(784, 1)
    return data


print(custom_im().shape)
print(use(custom_im()))
display_images(custom_im().reshape(28, 28) * 255, use(custom_im()))
