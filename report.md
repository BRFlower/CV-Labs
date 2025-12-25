### CNN图像分类任务（CIFAR-10）——卷积神经网络



#### **数据增强**

为了提高模型的泛化能力，采用了以下数据增强方法：

* **初始增强**：使用随机水平翻转、随机裁剪和高斯噪声。
* **最终增强**：为了进一步提升模型性能，采用了如下的增强方法：

  ```python
  transform = transforms.Compose([
      transforms.RandomCrop(32, padding=4),
      transforms.RandomHorizontalFlip(),
      transforms.RandAugment(num_ops=2, magnitude=9),
      transforms.ToTensor(),
      transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
  ])
  ```

  这种数据增强方式有效提升了模型的表现。对于VGG模型，在40epoch的优化后的准确率从86%提升至90%

#### 3. **网络架构**

* **VGG：**

  * 实现了VGG16架构，并在每个卷积层后添加了Batch Normalization（BN）和Dropout层，以防止过拟合。
  * VGG网络在初步测试中取得了85%的准确率，且经过数据增强后，准确率提升至90%。

* **ResNet：**

  * 使用了残差网络（ResNet）架构，包含多个残差块（ResBlock），并使用了全局平均池化（Global Average Pooling）来减少过拟合。
  * ResNet网络也应用了Batch Normalization和Dropout。

* **ResNeXt：**

  * 实现了ResNeXt架构，采用了瓶颈结构（Bottleneck）和分组卷积（Group Convolution）来提升模型的性能。
  * 同样使用了全局平均池化（Global Average Pooling）和Batch Normalization。

#### 4. **训练参数**

* **训练配置**：

  * 训练周期：40 epochs。
  * 优化器：使用Adam优化器，并设置了cosine学习率调度器。
  * 学习率：初始学习率为0.01，使用5个epoch的warm-up。
  * 使用了`RandAugment`进行数据增强。

  ```python
  transform = transforms.Compose([
      transforms.RandomCrop(32, padding=4),
      transforms.RandomHorizontalFlip(),
      transforms.RandAugment(num_ops=2, magnitude=9),
      transforms.ToTensor(),
      transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
  ])
  ```

* **训练过程**：

  * 采用了动态学习率调整（cosine annealing scheduler），帮助模型在训练过程中更好地收敛。
  * 通过调整网络架构和增加数据增强的力度，有效减少了过拟合现象。

#### 5. **实验结果**

* **VGG模型**：在原始配置下，VGG模型的准确率为85%，应用了数据增强后，准确率提升至90%。
* **ResNet模型**：ResNet网络最终的测试准确率接近90%。
* **ResNeXt模型**：ResNeXt一开始准确率不如预期，但是考虑到采用了分组卷积的方法参数量有所下降，因而支持更多的bottleneck*group，最后准确率达到85%(如果训练资源足够更多epoch应该还能提升)

![alt text](image.png)
![alt text](image-1.png)
![alt text](image-2.png)

![alt text](image-3.png)