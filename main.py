import numpy as np
import matplotlib
matplotlib.use('QtAgg')
import matplotlib.pyplot as plt
import cv2
from tensorflow.keras.datasets import mnist

(X,Y),(x,y) =mnist.load_data()

data_2 = X[Y == 2]

kernel_ngang = np.array([
    [1,2,2],
    [0,0,2],
    [-3,-3,-1]
])
kernel_cheo = np.array([
    [-1,-1,2],
    [-2,2,-1],
    [2,-1,-1]
])
kernel_Cong = np.array([
    [-1,2,-1],
    [-1,-1,2],
    [-1,2,-1]
])


kernel_thang = np.array([
    [1,0,-1],
    [2,0,-2],
    [1,0,-1]
])

sample = data_2[:25]
#print(sample.shape)

#cho mau
fig,ax = plt.subplots(5,5,figsize = (10,10))
ax = ax.flatten()
for i in range(25):

    resize_img = cv2.resize(sample[i], (15, 15))
    ax[i].imshow(resize_img,cmap='gray')
    ax[i].set_title(f"shape: {resize_img.shape}")
    ax[i].axis('off')

#cho tich chap ngang
fig2,ax2 = plt.subplots(5,5,figsize = (10,10))
ax2 = ax2.flatten()
for j in range(25):
    resize_img = cv2.resize(sample[j], (15, 15))
    out_ngang = cv2.filter2D(resize_img,-1,kernel_ngang)
    ax2[j].imshow(out_ngang,cmap='gray')
    ax2[j].set_title(f"shape: {out_ngang.shape}")
    ax2[j].axis('off')

#cho tich chap cheo
fig3,ax3 = plt.subplots(5,5,figsize = (10,10))
ax3 = ax3.flatten()
for j in range(25):
    resize_img = cv2.resize(sample[j], (15, 15))
    out_cheo = cv2.filter2D(resize_img,-1,kernel_cheo)
    ax3[j].imshow(out_cheo,cmap='gray')
    ax3[j].set_title(f"shape: {out_cheo.shape}")
    ax3[j].axis('off')

#cho tich chap cong
fig4,ax4 = plt.subplots(5,5,figsize = (10,10))
ax4 = ax4.flatten()
for j in range(25):
    resize_img = cv2.resize(sample[j], (15, 15))
    out_cong = cv2.filter2D(resize_img,-1,kernel_Cong)
    ax4[j].imshow(out_cong,cmap='gray')
    ax4[j].set_title(f"shape: {out_cong.shape}")
    ax4[j].axis('off')

#cho tich chap thang
fig5,ax5 = plt.subplots(5,5,figsize = (10,10))
ax5 = ax5.flatten()
for j in range(25):
    resize_img = cv2.resize(sample[j], (15, 15))
    out_thang = cv2.filter2D(resize_img,-1,kernel_thang)
    ax5[j].imshow(out_thang,cmap='gray')
    ax5[j].set_title(f"shape: {out_thang.shape}")
    ax5[j].axis('off')

plt.tight_layout()
plt.show()


resize_img = cv2.resize(sample[10],(15,15))
ngang = cv2.filter2D(resize_img,-1,kernel_ngang)
cheo = cv2.filter2D(resize_img,-1,kernel_cheo)
cong = cv2.filter2D(resize_img,-1,kernel_Cong)
thang = cv2.filter2D(resize_img,-1,kernel_thang)

print(resize_img)
print()
print(ngang)
print()
print(cheo)
print()
print(cong)
print()
print(thang)
print()