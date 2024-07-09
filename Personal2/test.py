import numpy as np
from PIL import Image
from neural_net1 import train, use, imagearray

img = Image.open("7_drawn copy.png")
new_i = img.resize((28, 28)).convert('L')
img_l = []
for x in range(28):
    for y in range(28):
        img_l.append(255-new_i.getpixel((y, x)))
data = np.array(img_l).reshape(784, 1)
# print(data)
# train()
use(imagearray[15].reshape(784, 1))
print()
use(data)