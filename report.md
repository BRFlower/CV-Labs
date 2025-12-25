# 1 Stereo Matching Algorithm

窗口大小尝试了5,9,15

估值函数使用了SSD, SAD, normalized_correlations

程序输出：
```
Running task1 ...
Computing disparity map for window_size=5, disparity_range=(0, 16), matching_function=SSD
Disparity stats: min= 0.0 max= 16.0 mean= 6.53569
算法运行时间: 9.11 秒
Computing disparity map for window_size=5, disparity_range=(0, 16), matching_function=SAD
Disparity stats: min= 0.0 max= 16.0 mean= 6.493164
算法运行时间: 9.46 秒
Running task2 with disparity maps from task1 ...
(cv_env) PS C:\Users\Administrator\Desktop\Problem_Set_4> python main.py --task 12
Running task1 ...
Computing disparity map for window_size=9, disparity_range=(0, 16), matching_function=SSD
Disparity stats: min= 0.0 max= 16.0 mean= 6.4135923
算法运行时间: 9.09 秒
Computing disparity map for window_size=9, disparity_range=(0, 16), matching_function=SAD
Disparity stats: min= 0.0 max= 16.0 mean= 6.3826227
算法运行时间: 9.20 秒
Running task2 with disparity maps from task1 ...
(cv_env) PS C:\Users\Administrator\Desktop\Problem_Set_4> python main.py --task 12
Running task1 ...
Computing disparity map for window_size=5, disparity_range=(0, 8), matching_function=SSD
Disparity stats: min= 0.0 max= 8.0 mean= 5.326624
算法运行时间: 4.98 秒
Computing disparity map for window_size=5, disparity_range=(0, 8), matching_function=SAD
Disparity stats: min= 0.0 max= 8.0 mean= 5.309308
算法运行时间: 4.97 秒
Computing disparity map for window_size=5, disparity_range=(0, 8), matching_function=normalized_correlation
Disparity stats: min= 0.0 max= 8.0 mean= 5.036151
算法运行时间: 29.21 秒
Computing disparity map for window_size=5, disparity_range=(0, 16), matching_function=SSD
Disparity stats: min= 0.0 max= 16.0 mean= 6.53569
算法运行时间: 9.65 秒
Computing disparity map for window_size=5, disparity_range=(0, 16), matching_function=SAD
Disparity stats: min= 0.0 max= 16.0 mean= 6.493164
算法运行时间: 9.27 秒
Computing disparity map for window_size=5, disparity_range=(0, 16), matching_function=normalized_correlation
Disparity stats: min= 0.0 max= 16.0 mean= 6.7573876
算法运行时间: 58.10 秒
Computing disparity map for window_size=5, disparity_range=(0, 32), matching_function=SSD
Disparity stats: min= 0.0 max= 32.0 mean= 6.8853536
算法运行时间: 21.97 秒
Computing disparity map for window_size=5, disparity_range=(0, 32), matching_function=SAD
Disparity stats: min= 0.0 max= 32.0 mean= 6.8149323
算法运行时间: 20.25 秒
Computing disparity map for window_size=5, disparity_range=(0, 32), matching_function=normalized_correlation
Disparity stats: min= 0.0 max= 32.0 mean= 7.932174
算法运行时间: 119.77 秒
Computing disparity map for window_size=9, disparity_range=(0, 8), matching_function=SSD
Disparity stats: min= 0.0 max= 8.0 mean= 5.4371924
算法运行时间: 5.17 秒
Computing disparity map for window_size=9, disparity_range=(0, 8), matching_function=SAD
Disparity stats: min= 0.0 max= 8.0 mean= 5.426125
算法运行时间: 5.15 秒
Computing disparity map for window_size=9, disparity_range=(0, 8), matching_function=normalized_correlation
Disparity stats: min= 0.0 max= 8.0 mean= 5.2074833
算法运行时间: 30.92 秒
Computing disparity map for window_size=9, disparity_range=(0, 16), matching_function=SSD
Disparity stats: min= 0.0 max= 16.0 mean= 6.4135923
算法运行时间: 9.69 秒
Computing disparity map for window_size=9, disparity_range=(0, 16), matching_function=SAD
Disparity stats: min= 0.0 max= 16.0 mean= 6.3826227
算法运行时间: 9.18 秒
Computing disparity map for window_size=9, disparity_range=(0, 16), matching_function=normalized_correlation
Disparity stats: min= 0.0 max= 16.0 mean= 6.507894
算法运行时间: 52.76 秒
Computing disparity map for window_size=9, disparity_range=(0, 32), matching_function=SSD
Disparity stats: min= 0.0 max= 32.0 mean= 6.5465674
算法运行时间: 17.57 秒
Computing disparity map for window_size=9, disparity_range=(0, 32), matching_function=SAD
Disparity stats: min= 0.0 max= 32.0 mean= 6.4910483
算法运行时间: 18.50 秒
Computing disparity map for window_size=9, disparity_range=(0, 32), matching_function=normalized_correlation
Disparity stats: min= 0.0 max= 32.0 mean= 6.8654876
算法运行时间: 99.58 秒
Computing disparity map for window_size=15, disparity_range=(0, 8), matching_function=SSD
Disparity stats: min= 0.0 max= 8.0 mean= 5.45506
算法运行时间: 5.26 秒
Computing disparity map for window_size=15, disparity_range=(0, 8), matching_function=SAD
Disparity stats: min= 0.0 max= 8.0 mean= 5.4358273
算法运行时间: 5.21 秒
Computing disparity map for window_size=15, disparity_range=(0, 8), matching_function=normalized_correlation
Disparity stats: min= 0.0 max= 8.0 mean= 5.3134766
算法运行时间: 28.36 秒
Computing disparity map for window_size=15, disparity_range=(0, 16), matching_function=SSD
Disparity stats: min= 0.0 max= 16.0 mean= 6.242097
算法运行时间: 9.68 秒
Computing disparity map for window_size=15, disparity_range=(0, 16), matching_function=SAD
Disparity stats: min= 0.0 max= 16.0 mean= 6.208261
算法运行时间: 9.57 秒
Computing disparity map for window_size=15, disparity_range=(0, 16), matching_function=normalized_correlation
Disparity stats: min= 0.0 max= 16.0 mean= 6.271801
算法运行时间: 53.48 秒
Computing disparity map for window_size=15, disparity_range=(0, 32), matching_function=SSD
Disparity stats: min= 0.0 max= 32.0 mean= 6.2931585
算法运行时间: 17.62 秒
Computing disparity map for window_size=15, disparity_range=(0, 32), matching_function=SAD
Disparity stats: min= 0.0 max= 32.0 mean= 6.2412744
算法运行时间: 16.81 秒
Computing disparity map for window_size=15, disparity_range=(0, 32), matching_function=normalized_correlation
Disparity stats: min= 0.0 max= 32.0 mean= 6.387234
算法运行时间: 94.62 秒
Running task2 with disparity maps from task1 ...
(cv_env) PS C:\Users\Administrator\Desktop\Problem_Set_4> python main.py --task 12
Running task1 ...
Computing disparity map for window_size=5, disparity_range=(0, 8), matching_function=SSD
Disparity stats: min= 0.0 max= 8.0 mean= 5.326624
算法运行时间: 5.55 秒
Computing disparity map for window_size=5, disparity_range=(0, 8), matching_function=SAD
Disparity stats: min= 0.0 max= 8.0 mean= 5.309308
算法运行时间: 5.56 秒
Computing disparity map for window_size=5, disparity_range=(0, 8), matching_function=normalized_correlation
Disparity stats: min= 0.0 max= 8.0 mean= 5.036151
算法运行时间: 31.38 秒
Computing disparity map for window_size=5, disparity_range=(0, 16), matching_function=SSD
Disparity stats: min= 0.0 max= 16.0 mean= 6.53569
算法运行时间: 9.79 秒
Computing disparity map for window_size=5, disparity_range=(0, 16), matching_function=SAD
Disparity stats: min= 0.0 max= 16.0 mean= 6.493164
算法运行时间: 10.57 秒
Computing disparity map for window_size=5, disparity_range=(0, 16), matching_function=normalized_correlation
Disparity stats: min= 0.0 max= 16.0 mean= 6.7573876
算法运行时间: 60.44 秒
Computing disparity map for window_size=5, disparity_range=(0, 32), matching_function=SSD
Disparity stats: min= 0.0 max= 32.0 mean= 6.8853536
算法运行时间: 18.45 秒
Computing disparity map for window_size=5, disparity_range=(0, 32), matching_function=SAD
Disparity stats: min= 0.0 max= 32.0 mean= 6.8149323
算法运行时间: 17.83 秒
Computing disparity map for window_size=5, disparity_range=(0, 32), matching_function=normalized_correlation
Disparity stats: min= 0.0 max= 32.0 mean= 7.932174
算法运行时间: 109.00 秒
Computing disparity map for window_size=9, disparity_range=(0, 8), matching_function=SSD
Disparity stats: min= 0.0 max= 8.0 mean= 5.4371924
算法运行时间: 5.51 秒
Computing disparity map for window_size=9, disparity_range=(0, 8), matching_function=SAD
Disparity stats: min= 0.0 max= 8.0 mean= 5.426125
算法运行时间: 5.42 秒
Computing disparity map for window_size=9, disparity_range=(0, 8), matching_function=normalized_correlation
Disparity stats: min= 0.0 max= 8.0 mean= 5.2074833
算法运行时间: 29.49 秒
Computing disparity map for window_size=9, disparity_range=(0, 16), matching_function=SSD
Disparity stats: min= 0.0 max= 16.0 mean= 6.4135923
算法运行时间: 9.68 秒
Computing disparity map for window_size=9, disparity_range=(0, 16), matching_function=SAD
Disparity stats: min= 0.0 max= 16.0 mean= 6.3826227
算法运行时间: 9.34 秒
Computing disparity map for window_size=9, disparity_range=(0, 16), matching_function=normalized_correlation
Disparity stats: min= 0.0 max= 16.0 mean= 6.507894
算法运行时间: 53.43 秒
Computing disparity map for window_size=9, disparity_range=(0, 32), matching_function=SSD
Disparity stats: min= 0.0 max= 32.0 mean= 6.5465674
算法运行时间: 16.95 秒
Computing disparity map for window_size=9, disparity_range=(0, 32), matching_function=SAD
Disparity stats: min= 0.0 max= 32.0 mean= 6.4910483
算法运行时间: 17.06 秒
Computing disparity map for window_size=9, disparity_range=(0, 32), matching_function=normalized_correlation
Disparity stats: min= 0.0 max= 32.0 mean= 6.8654876
算法运行时间: 97.42 秒
Computing disparity map for window_size=15, disparity_range=(0, 8), matching_function=SSD
Disparity stats: min= 0.0 max= 8.0 mean= 5.45506
算法运行时间: 4.91 秒
Computing disparity map for window_size=15, disparity_range=(0, 8), matching_function=SAD
Disparity stats: min= 0.0 max= 8.0 mean= 5.4358273
算法运行时间: 4.87 秒
Computing disparity map for window_size=15, disparity_range=(0, 8), matching_function=normalized_correlation
Disparity stats: min= 0.0 max= 8.0 mean= 5.3134766
算法运行时间: 28.48 秒
Computing disparity map for window_size=15, disparity_range=(0, 16), matching_function=SSD
Disparity stats: min= 0.0 max= 16.0 mean= 6.242097
算法运行时间: 9.36 秒
Computing disparity map for window_size=15, disparity_range=(0, 16), matching_function=SAD
Disparity stats: min= 0.0 max= 16.0 mean= 6.208261
算法运行时间: 9.18 秒
Computing disparity map for window_size=15, disparity_range=(0, 16), matching_function=normalized_correlation
Disparity stats: min= 0.0 max= 16.0 mean= 6.271801
算法运行时间: 49.85 秒
Computing disparity map for window_size=15, disparity_range=(0, 32), matching_function=SSD
Disparity stats: min= 0.0 max= 32.0 mean= 6.2931585
算法运行时间: 16.90 秒
Computing disparity map for window_size=15, disparity_range=(0, 32), matching_function=SAD
Disparity stats: min= 0.0 max= 32.0 mean= 6.2412744
算法运行时间: 16.89 秒
Computing disparity map for window_size=15, disparity_range=(0, 32), matching_function=normalized_correlation
Disparity stats: min= 0.0 max= 32.0 mean= 6.387234
算法运行时间: 98.82 秒
Running task2 with disparity maps from task1 ...

```

According to the comparison of your disparity maps and ground truth maps under different
settings, report and discuss

1. How does the running time depend on window size, disparity range, and matching function?

时间评估：

window size体现了点匹配损失函数的计算范围，与运算时间成正相关（应该是numpy做了矩阵计算优化，并没有对运行时间产生较大影响）

SSD和SAD函数运行时间相当都比较短，normalized_correlations运行时间长很多，因为需要更多浮点运算和归一化操作

disparity range体现了寻找点的范围，即循环规模，近似一次方正比

2. Which window size works the best for different matching functions?

窗口过小，对噪声敏感，特征提取可能不足，难以生成质量高的匹配

窗口过大，边缘模糊，真正关键点所占权重被稀释，可能产生错误匹配

从实践效果看，中等大小的窗口如9,11效果相对最好

3. What is the maximum disparity range that makes sense for the given stereo pair?

32左右为极限，取(0,48)或更大范围时会出现大量错误匹配，效果变差

而且，从输出的统计来看，大部分有效视差值集中在较小范围内，过大的视差范围只会增加计算负担而不会提高匹配质量

4. Which matching function may work better for the given stereo pair?
With the results above

SAD：表现最好，运行时间短且匹配效果稳定，对光照变化相对不敏感
SSD：效果与SAD接近，但对噪声稍敏感
Normalized correlation：理论上最鲁棒，但计算开销大，在实验中也没有体现出结果的优势

5. Discuss the trade-offs between different hyperparameters on quality and time.

大窗口提高匹配稳定性但增加计算时间
大视差范围提高匹配完整性但显著增加计算时间
复杂匹配函数提高理论精度但实际收益有限

6. Choose the best hyperparameters and show the corresponding disparity map.

比较而言，window size = 9 ， disparity = 16，使用SAD比较好
![[output\task1_tsukuba_9_0_16_SAD.png]]

7. Compare the best disparity map with the ground truth map, discuss the differences and
limitations of basic stereo matching.

与CV的结果相比，背景有噪声（也许可以通过调整阈值修正），匹配失败的点较多，整体边缘不够明确，细节有缺失（比如说台灯的臂计算有误被背景隔断）

基本立体匹配算法的限制总结：

    缺乏全局约束，结果不够平滑

    无法有效处理遮挡区域
    
    对纹理较少区域效果差
    
    计算效率相对较低
    
    对参数选择敏感，需要手动调整


# 2 Depth from disparitt

通过相似三角形推导，得到  
$$\frac{focal_length}{depth_{x,y}} = \frac{disparity_{x,y}} / {baseline} $$

于是depth(p) = (focal_length × baseline) / disparity(p)
注意disparity在分母上，要进行过滤筛选 valid mask : disparity(p) > 1e-5

focal_length, baseline与点云的深度成正比，为可调的独立参数

最后确定focal_length * baseline = 2000可以得到合理的结果

计算完depth_map要进行outlier过滤，得到valid_mask

比较：
OpenCV的方法速度更快，自定义方法速度较慢但可以接受，理论可调参数更多；从效果看，OpenCV方法更稳定，自定义方法背景细节不足而且有很多噪点，前景的分界线模糊

注：发现使用同样的参数task 02和task 12的结果显著不同，原因推测是OpenCV的StereoBM输出视差值并非像素值而是要额外除以16，因此在task1代码返回disparity map时乘了16与OpenCV保持一致（后续也同样做了处理）

点云效果示意（baseline = 100, focal_length = 200）
![[image.png]]

# 3 Stereo Matching with Dynamic Programming
----------------- Task 3 -----------------
Task3 DP算法运行时间: 39.67 秒
Running task2 with disparity maps from task3 ...

disparity图特点是更加平滑了，但是有"拉丝"现象，需要选择合适的penalty_ignore惩罚

改用Gaussian-weighted SAD计算损失，重视窗口中心，精度更

使用参数：window_size = 11, disparity_range = (0, 16), matching_function = Gaussian-weighted SAD, penalty_ignore = 0.05

![[image-1.png]]