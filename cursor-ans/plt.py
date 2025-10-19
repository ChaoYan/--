import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-3, 3, 100)
y = np.linspace(-1, 1, 100)
X, Y = np.meshgrid(x, y)
Z = np.sin(np.sqrt(X**2 + Y**2))

xx = x.reshape(1, -1)
yy = y.reshape(-1, 1)
zz = np.sin(np.sqrt(xx ** 2 + yy**2))

plt.subplot(2,1,1)
plt.imshow(zz)
plt.subplot(2,1,2)
plt.imshow(Z)
plt.show()
