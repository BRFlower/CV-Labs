1. gradient
   使用三维卷积核，为了保证图像前后大小一致，先进行padding，然后卷积；参考AI改成了使用ndimage.sobel的卷积

2. harris_response
    计算图像的x,y方向梯度，于是在单位向量(x,y)方向的变化量为$\begin{pmatrix}x&y\end{pmatrix}\begin{pmatrix}Ix^2&IxIy\\IxIy&Iy^2\end{pmatrix}\begin{pmatrix}x\\y\end{pmatrix}$中间矩阵两个特征值$\lambda_1,\lambda_2$决定是否角点$\lambda_1\lambda_2 - \alpha * (\lambda_1+\lambda_2)^2$等价于$det - alpha * trace ^ 2$
    使用np.ones取局部均值；为了降低图片噪声的影响，先对图像高斯滤波，然后求x,y梯度

1. corner_selection
   对于R矩阵进行非极大值抑制，先把小于阈值的点设成零，然后算圆形区域的极大值local_max，每个位置只有等于localmax的非0值才会算作corner

2. histogram_of_gradients
   特征点pixel周围像素的梯度方向沿圆周均匀分成16类，累计计算梯度直方图作为特征点的特征向量，旋转使得主方向在数组中间维持旋转不变性
   计算梯度前要把img进行高斯滤波，否则误差过大，无法正确匹配；直方图feature的l2归一化(l1归一化由于和基本都一样所以等价不变)似乎会好一点；

3. feature_matching test
   计算出两张图的feature point，feature point较小的图片一一比对feature量更多的图片，只有当相似度（histogram_of_gradient的间距）显著小于其他对时才认为匹配
   发现混入错误匹配，推测是由于只有一张图存在的特征点优先进行匹配导致错误匹配，于是改用双向匹配算法，只有相互都是最优匹配点才能匹配成功，代价是匹配对数会下降，因此调整了阈值参数

   原feature matching的坐标表示顺序和np.array的存储顺序一样，都是先行数后列数即(y,x)与plt.plot相反，发现问题后重新做了交换

4. stich_blending   最终未修改
5. generate_panorama
    原始方法是将左右的图像一个一个拼接到最终的图像上，导致图片数量大的时候特征点重合越来越少，于是改用先计算相邻的换矩阵，通过矩阵复合得到每个图像。然而blending方法会改变图像的坐标，所以变换到一个大的画布上（保证坐标不会再更改）然后进行融合（使用AI编程辅助）

