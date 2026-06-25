# 1-bit 相位恢复：计数法 vs 谱法估计 $\|\mathbf{x}\|$

在 dither 阈值 $\tau_i \sim \mathrm{Unif}[0,\lambda]$ 的 1-bit 相位恢复中，谱初始化需要估计信号范数 $\|\mathbf{x}\|$。本文档对比两种标定曲线（calibration curve）$f(r)$，其中 $r = \|\mathbf{x}\|/\lambda$。对应实现见 `optim.py` 中的 `f_count` / `f_spectral`。

---

## 模型

测量模型：

$$
y_i = \mathrm{sign}\bigl(|\mathbf{a}_i^\top \mathbf{x}| - \tau_i\bigr), \qquad
\mathbf{a}_i \sim \mathcal{N}(0, I_n), \quad \tau_i \sim \mathrm{Unif}[0,\lambda].
$$

定义 shifted 样本矩阵：

$$
\hat{\mathbf{S}}_{\mathbf{x}} = \frac{1}{m}\sum_{i=1}^m \mathbf{1}\bigl(y_i = 1\bigr)\, \mathbf{a}_i \mathbf{a}_i^\top
= \frac{1}{m}\sum_{i=1}^m \mathbf{1}\bigl(|\mathbf{a}_i^\top \mathbf{x}| \geq \tau_i\bigr)\, \mathbf{a}_i \mathbf{a}_i^\top.
$$

其期望具有形式 $\mathbb{E}\hat{\mathbf{S}}_{\mathbf{x}} = a_{\mathbf{x}}\, \mathbf{x}\mathbf{x}^\top + b_{\mathbf{x}} I_n$，最大特征值满足

$$
\lambda_1\bigl(\mathbb{E}\hat{\mathbf{S}}_{\mathbf{x}}\bigr)
= a_{\mathbf{x}}\|\mathbf{x}\|^2 + b_{\mathbf{x}}.
$$

---

## 方法一：计数标定 $f_{\mathrm{count}}$

用 $y_i=1$ 的比例估计 $\|\mathbf{x}\|$：

$$
\frac{1}{m}\sum_{i=1}^m \mathbf{1}(y_i=1)
\;\approx\;
\mathbb{E}\,\mathbf{1}\bigl(|\mathbf{a}_i^\top \mathbf{x}| \geq \tau_i\bigr)
= f_{\mathrm{count}}\!\left(\frac{\|\mathbf{x}\|}{\lambda}\right).
$$

对 $\tau \sim \mathrm{Unif}[0,\lambda]$ 展开概率，令 $r = \|\mathbf{x}\|/\lambda$，可得

$$
f_{\mathrm{count}}(r)
= \sqrt{\frac{2}{\pi}}\, r\left(1 - e^{-1/(2r^2)}\right)
+ 2\,\Phi\!\left(-\frac{1}{r}\right),
$$

其中 $\Phi$ 为标准正态 CDF。等价地，记 $\phi$ 为标准正态 PDF，

$$
2\,\Phi\!\left(-\frac{1}{r}\right) = 2\int_{1/r}^{\infty} \phi(u)\,du.
$$

**反演**：给定经验比例 $\hat{p} = \frac{1}{m}\sum_i \mathbf{1}(y_i=1)$，解 $f_{\mathrm{count}}(\hat{r}) = \hat{p}$，再取 $\widehat{\|\mathbf{x}\|} = \hat{r}\,\lambda$。

---

## 方法二：谱标定 $f_{\mathrm{spectral}}$

用 $\hat{\mathbf{S}}_{\mathbf{x}}$ 的最大特征值 $\lambda_1(\hat{\mathbf{S}}_{\mathbf{x}})$ 估计：

$$
\lambda_1(\hat{\mathbf{S}}_{\mathbf{x}})
\;\underset{\approx}{\sim}\;
\lambda_1\bigl(\mathbb{E}\hat{\mathbf{S}}_{\mathbf{x}}\bigr)
= a_{\mathbf{x}}\|\mathbf{x}\|^2 + b_{\mathbf{x}}
= f_{\mathrm{spectral}}\!\left(\frac{\|\mathbf{x}\|}{\lambda}\right).
$$

将 $a_{\mathbf{x}}\|\mathbf{x}\|^2$ 与 $b_{\mathbf{x}}$ 相加，$f_{\mathrm{spectral}}$ 的第一项系数是 $f_{\mathrm{count}}$ 的两倍：

$$
\begin{aligned}
f_{\mathrm{spectral}}(r)
&= \frac{2}{\sqrt{2\pi}}\, r\left(1 - e^{-1/(2r^2)}\right)
+ \frac{2}{\sqrt{2\pi}}\, r\left(1 - e^{-1/(2r^2)}\right)
+ 2\int_{1/r}^{\infty} \phi(u)\,du \\
&= 2\sqrt{\frac{2}{\pi}}\, r\left(1 - e^{-1/(2r^2)}\right)
+ 2\int_{1/r}^{\infty} \phi(u)\,du,
\qquad r = \frac{\|\mathbf{x}\|}{\lambda}.
\end{aligned}
$$

即 $f_{\mathrm{spectral}}$ 在 $f_{\mathrm{count}}$ 的基础上，将线性主项系数乘以 2，尾部积分项相同。

**反演**：给定 $\lambda_1(\hat{\mathbf{S}}_{\mathbf{x}})$，解 $f_{\mathrm{spectral}}(\hat{r}) = \lambda_1(\hat{\mathbf{S}}_{\mathbf{x}})$，再取 $\widehat{\|\mathbf{x}\|} = \hat{r}\,\lambda$。

---

## 单调性

两种标定曲线在 $r > 0$ 上严格单调递增，因此可用二分法反演（见 `optim.invert_f`）。

以 $f_{\mathrm{spectral}}$ 为例，对 $r$ 求导：

$$
\begin{aligned}
f_{\mathrm{spectral}}'(r)
&= \frac{2}{\sqrt{2\pi}}\left[
\left(1 - e^{-1/(2r^2)}\right) + \frac{1}{r^2}\, e^{-1/(2r^2)}
\right]
+ \frac{2}{r^2}\,\phi\!\left(\frac{1}{r}\right) \\
&= \frac{2}{\sqrt{2\pi}}\, e^{-1/(2r^2)}
\left(
2 e^{1/(2r^2)} - 2 - \frac{1}{r^2}
\right) > 0.
\end{aligned}
$$

最后一步用到 $e^x - 1 > x$（$x > 0$），取 $x = 1/(2r^2)$ 即可。

$f_{\mathrm{count}}'(r)$ 形式相同，只是主项系数为 $\sqrt{2/\pi}$ 而非 $2\sqrt{2/\pi}$。

---

## 与代码的对应

| 量 | 公式 | 代码 |
|---|---|---|
| 计数标定 | $f_{\mathrm{count}}(r)$ | `optim.f_count` |
| 谱标定 | $f_{\mathrm{spectral}}(r)$ | `optim.f_spectral` |
| 导数 | $f'_{\mathrm{count}}, f'_{\mathrm{spectral}}$ | `optim.f_count_derivative`, `optim.f_spectral_derivative` |
| 反演 | $f(\hat{r}) = \hat{s}$ | `optim.invert_f` |
| 范数估计 | count / spectral | `spectral_initialization(..., norm_method=...)` |

运行对比实验：

```bash
python run_spectral_comparison.py
```
