from matplotlib import pyplot as plt
import numpy as np
random_nums = []
for _ in range(100):
    counts = []
    random_nums.append(np.random.randn())
    step = 0.2
    for increment in range(100):
        min_r = -10 + step*increment
        max_r = -10 + step*(increment+1)
        cur_count = 0
        for num in random_nums:
            if min_r < num < max_r: cur_count += 1
        counts.append(cur_count)
    plt.bar(range(len(counts)), counts)
    plt.show()
    plt.pause(0.1)

