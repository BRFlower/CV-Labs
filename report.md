### 1.1
$x_{i}' = \frac{x_{i}}{w}$

优势:
1. 避免除法 $\left( \frac{x}{y},z \right) by (x,yz,y)$
2. 有些包含常数的计算也可以写成线性变换的形式 $(x,y) \to (x+y,y+1)  into (x,y,z)\to (x+y,y+z,z)$

小孔相机模型中（对于凸透镜相机，近似成像在焦点处，公式类似）
$$
\begin{lgathered}
原物体：(x,y,z);\\
像：距离f，x' = \frac{x}{z}f, y' = \frac{y}{z}f,即\left( \frac{xf}{z}, \frac{yf}{z} \right)\\
用齐次坐标则表示为\left( x,y, \frac{z}{f} \right)
\end{lgathered}
$$

### 1.2
![[未命名 2025-10-04 15.16.56.excalidraw]]
C为相机位置，y为近景，H为远景
移动相机-改变l，控制物体在相机内的高度不变$y_{0}$
$$
\begin{lgathered}
\frac{y_{0}}{f} = \frac{y}{l} \implies f = \frac{l}{y}y_{0}\\
\frac{H}{l+d} = \frac{H'}{f} = \frac{yH'}{ly_{0}}\\
H' = \frac{ly_{0}H}{y(l+d)} 正比于  \frac{l}{l+d}\\
拉近距离， H'缩小，镜头范围内远景的范围增大，而且焦距变短造成扭曲效果增强
\end{lgathered}
$$


### 2.1-2
![[未命名 2025-10-04 15.38.56.excalidraw]]
取平行于x轴的橙线在图片中交于一点为消失点，图片中过该点，平行于y轴的线为消失线。
任意平行且垂直于z轴的一组直线在图片上交于一点，该点在消失线上
$$
\begin{lgathered}
x'表示横向像素坐标，y'表示纵向像素坐标\\
\begin{pmatrix}
x' \\
y' \\
w'
\end{pmatrix} =\begin{pmatrix}
0 & f & 0 & m \\
0 & 0 & f & n \\
-1 & 0 & 0 & k
\end{pmatrix} \times \begin{pmatrix}
x \\
y \\
z \\
1
\end{pmatrix}
以相机中心即消失点位置为像素坐标的原点，横向右x轴+，向上为y轴+\\
相机坐标(13.4,4.5,H)为相机坐标系下的原点，和当前坐标系相比\\
仅进行了平移和交换坐标顺序\\
因此\begin{pmatrix}
0 & f & 0 & m \\
0 & 0 & f & n \\
-1 & 0 & 0 & k
\end{pmatrix} \times \begin{pmatrix}
13.4 \\
4.5 \\
H \\
1
\end{pmatrix} = \begin{pmatrix}
0 \\
0 \\
0
\end{pmatrix}\\
另外，有\begin{pmatrix}
0 & f & 0 & m \\
0 & 0 & f & n \\
-1 & 0 & 0 & k
\end{pmatrix} \times \begin{pmatrix}
0 \\
3.74 \\
0.76 \\
1
\end{pmatrix} = \begin{pmatrix}
wX_{picture} \\
wY_{picture} \\
w
\end{pmatrix}其中X,Y为从图像中测得的像素坐标\\
联立可解出所有内参\\
两式相加消去m,n,k\\
\begin{cases}
0.76f=wX_{P} \\
(H-0.76)f = wY_{P} \\
-13.4 = w
\end{cases}\\
\frac{Y_{P}}{X_{P}} \approx \frac{4.5}{7.5}\\
于是H \approx 1.22(m)
\end{lgathered}
$$


```python

def cross_correlation_2d(input, kernel):
	x = input.size()
	input_padd = numpy.zero
```