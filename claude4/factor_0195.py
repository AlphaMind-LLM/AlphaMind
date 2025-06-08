import inspect
import numpy as np
from operators import rank, divide, multiply, subtract, ts_decay_linear, ts_rank, s_log_1p, ts_std_dev, add, ts_delta, ts_covariance

def factor_0195(data, **kwargs):
    """
    数学表达式: multiply(subtract(ts_decay_linear(rank(close), 10), ts_rank(divide(s_log_1p(volume), add(ts_std_dev(vwap, 7), 1e-6)), 8)), ts_rank(ts_covariance(ts_delta(high, 1), ts_delta(low, 5), 6), 9))
    中文描述: 该创新因子旨在综合捕捉股票的多维度市场动态，包括经过衰减处理的价格动量、量价波动关系以及潜在的价格反转信号，并引入了对波动率偏度的考量。它在参考因子0161、0101、0042和0049的基础上进行了参数与逻辑的优化调整，并吸收了前几次迭代的经验，旨在提高因子的预测稳定性和IC表现。主要创新点包括：
    1.  **衰减式价格动量捕捉**：不再直接对VWAP进行衰减，而是对收盘价的排名进行10日线性衰减处理。这样可以更敏感地捕捉近期价格动量，并对相对强势/弱势的股票赋予更高的权重，同时线性衰减确保近期数据的影响更大，而非简单的时间差分，减少噪声。
    2.  **量价波动率比率优化**：引入了带符号对数处理的成交量（s_log_1p），用于平滑成交量的极端值并保留其方向性。这部分与7日VWAP的标准差进行比率计算并取8日时间序列排名。使用VWAP的标准差而非close的标准差，更能体现交易密集区间的波动性，分母添加 1e-6 是为了防止除以零，提高计算的鲁棒性。该项旨在识别在特定动量和波动性背景下的量价交易状态，例如强劲上涨中的放量或健康回调中的缩量。
    3.  **高低点变化协方差反转信号**：因子核心部分乘以此反转信号。这个信号是最高价一日变化量与最低价五日变化量在过去6天内的协方差的9日时间序列排名。协方差能够捕获高低点变化之间的同步性或背离性。例如，当股价上涨时，如果最高价和最低价都在增加，表明趋势健康；如果最高价在增加而最低价在下降，可能预示着波动加剧或潜在反转。通过协方差，旨在捕捉更复杂的价格结构，识别在高低点形成过程中蕴含的反转势能。

    组合逻辑及应用场景：
    -   将衰减式价格动量与量价波动率比率进行减法运算，旨在筛选出那些在保持良好动量的同时，量价关系也呈现出健康状态的股票。
    -   最后乘以协方差反转信号，意味着在寻找价格动量和量价配合的基础上，进一步确认是否存在高点和低点变化的协同或背离，预示着潜在的趋势转折。
    -   **应用场景**：1. **短期趋势判断与反转识别**：因子值高可能预示着股票具有较强的上升动量，并伴随着量价关系的健康以及高低点变化的协同，可作为买入信号。反之，过低的因子值可能预示着趋势的衰竭或反转。2. **交易机会捕捉**：当因子值从低位显著回升或从高位开始下降时，可能提供短期的交易机会。3. **辅助风险管理**：对于高因子值股票，也要结合协方差反转信号的解读，警惕潜在的高位反转风险。
    """

    # 1. 衰减式价格动量捕捉: ts_decay_linear(rank(close), 10)
    rank_close = rank(data['close'])
    decay_rank_close = ts_decay_linear(rank_close, d=10)

    # 2. 量价波动率比率优化: ts_rank(divide(s_log_1p(volume), add(ts_std_dev(vwap, 7), 1e-6)), 8)
    log_volume = s_log_1p(data['vol'])
    vwap_std_dev = ts_std_dev(data['vwap'], d=7)
    # 确保分母不为零，避免NaN/Inf
    safe_vwap_std_dev = add(vwap_std_dev, 1e-6)
    volume_volatility_ratio = divide(log_volume, safe_vwap_std_dev)
    ts_rank_volume_volatility = ts_rank(volume_volatility_ratio, d=8)

    # 3. 高低点变化协方差反转信号: ts_rank(ts_covariance(ts_delta(high, 1), ts_delta(low, 5), 6), 9)
    delta_high = ts_delta(data['high'], d=1)
    delta_low = ts_delta(data['low'], d=5)
    covariance_high_low = ts_covariance(delta_high, delta_low, d=6)
    ts_rank_covariance = ts_rank(covariance_high_low, d=9)

    # 最终因子表达式
    term1 = subtract(decay_rank_close, ts_rank_volume_volatility)
    factor = multiply(term1, ts_rank_covariance)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()