import numpy as np
import matplotlib.pyplot as plt

vectors = [np.random.randn(2), np.random.randn(2), np.random.randn(2)]
print(vectors)

i_h = [-1,
       0]
j_h = [0,
       1]

matrix = [[i_h[0], j_h[0]], [i_h[1], j_h[1]]]

def vectXscalar(vect, scalar):
    return [vect[0] * scalar, vect[1] * scalar]
def vectPLUSvect(vect1, vect2):
    return [vect1[0] + vect2[0], vect1[1] + vect2[1]]
def vectXMatrix(matrix, vect):
    i_h = [matrix[0][0], matrix[1][0]]
    j_h = [matrix[0][1], matrix[1][1]]
    return vectPLUSvect(vectXscalar(i_h, vect[0]), vectXscalar(j_h, vect[1]))

vectors2 = []
for vect in vectors:
    vectors2.append(vectXMatrix(matrix, vect))

# Creating plot
fig, ax = plt.subplots()
# ax.quiver([0]*2, [0]*2, [0, 1], [1, 0], angles='xy', scale_units='xy', scale=1, color='b')
ax.quiver([0] * 2, [0] * 2, i_h[:1] + j_h[:1], i_h[1:] + j_h[1:], angles='xy', scale_units='xy', scale=1, color='g')
ax.quiver([0] * len(vectors), [0] * len(vectors), [x[0] for x in vectors], [x[1] for x in vectors], angles='xy',
          scale_units='xy', scale=1, color='r')
ax.quiver([0] * len(vectors2), [0] * len(vectors2), [x[0] for x in vectors2], [x[1] for x in vectors2], angles='xy',
          scale_units='xy', scale=1, color='b')
ax.set_title('Quiver plot with one arrow')

ax.set_xlim([-4, 4])
ax.set_ylim([-4, 4])

# Show the plot along with the grid
plt.gca().set_aspect("equal")
plt.grid()
plt.show()

# inputs = [1.0, 2.0, 3.0, 2.5]
# weights = [[0.2, 0.8, -0.5, 1.0],
#            [0.5, -0.91, 0.26, -0.5],
#            [-0.26, -0.27, 0.17, 0.87]]
#
# biases = [2.0, 3.0, 0.5]
#
# output = np.dot(weights, inputs) + biases
# print(output)
