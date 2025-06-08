import inspect
import numpy as np
from operators import rank, ts_corr, ts_delta, ts_decay_linear, ts_rank, ts_std_dev, add, multiply, divide

def factor_0403(data, **kwargs):
    """
    数学表达式: (rank(ts_corr(ts_delta(add(multiply(close, 0.7), multiply(vwap, 0.3)), 1), vol, 5)) * ts_rank(ts_decay_linear(ts_std_dev(returns, 10) / ts_std_dev(returns, 30), 5), 10)) / (ts_std_dev(amount, 90) + 1)
    中文描述: VolPriceMomentumReversal因子旨在捕捉短期价格动量与成交量趋势的结合，并融入波动率反转和长期成交额稳定性考量。该因子通过三个主要部分构建：

    1.  **加权价格变化与成交量相关性排名**：
        *   计算 `close` 和 `vwap` 加权后的价格 (`close * 0.7 + vwap * 0.3`) 的1日变化量 (`ts_delta(...)`)，此举更综合地反映了一日内价格变化的动能，并加入了成交量加权的影响。
        *   计算该变化量与 `vol` 的5日相关性 (`ts_corr(...)`)。 这旨在捕捉近期价格动能是否得到了成交量的配合。例如，价涨量增或价跌量增（放量下跌）都可能产生不同的信号。
        *   对该相关性进行 `rank` 排序。高排名表示加权价格变化与成交量的正相关性较强或负相关性较弱，可能暗示趋势的延续或反转。
        *   **创新点**：借鉴 factor_0231 中使用加权价格变化，但将其与 `vol` 相关联，并使用更短期的相关性周期（5日），旨在捕捉近期量价配合的即时信号。权重调整 (`close * 0.7 + vwap * 0.3`) 旨在平衡收盘价和日内成交量加权均价的影响。

    2.  **衰减波动率比率的时序排名**：
        *   计算短期收益率波动率（10日 `ts_std_dev(returns, 10)`）与长期收益率波动率（30日 `ts_std_dev(returns, 30)`）的比值。这个比值旨在发现波动率的相对变化，例如，如果短期波动率小于长期波动率，可能预示着波动率收敛或即将反转。
        *   对该比值进行5日线性衰减处理 (`ts_decay_linear(...)`)，使得近期波动率比值对信号的影响更大，增强对最新市场状态的响应。
        *   对衰减后的比值进行10日时间序列排名 (`ts_rank(...)`)。`ts_rank` 关注时间序列上的相对变化，有助于识别波动率特征在历史中的相对强势或弱势。
        *   **创新点**：从 factor_0130 中提取波动率比值的概念，并引入 `ts_decay_linear` 和 `ts_rank` 组合使用，强化对近期波动率趋势的感知，而非简单地进行横截面排序，更适合捕捉波动率的反转信号。

    3.  **长期成交额波动率标准化**：
        *   使用过去90日的日成交额标准差 (`ts_std_dev(amount, 90)`) 作为分母进行标准化，并加1防止除以零。这借鉴了 factor_0231 的波动率调整思路，但从价格波动率转向成交额波动率，旨在对因子值进行基于市场活跃度“稳定性”的调整。成交额的稳定性可能反映市场交易环境的健康程度。
        *   **创新点**：将标准化基准从价格波动率改为 `amount` 的波动率，更侧重于调整信号的市场流动性和交易活跃度的风险暴露，而非纯粹的价格风险。

    **应用场景**：
    *   **趋势与反转策略**：因子值高可能表明股价处于量价合力的趋势中，且波动率可能趋于稳定，适合作趋势跟踪。同时，波动率比率的变化也可能指示潜在的反转机会。
    *   **流动性风险考量**：通过成交额波动率的标准化，该因子在一定程度上考虑了股票的流动性特征，有助于避免在流动性差的股票上产生虚假信号。
    *   **多因子组合**：作为一个结合了价格、成交量和波动率信息的新型因子，可与其他基本面或技术因子结合，构建更稳健的投资组合。
    """

    # 1. 加权价格变化与成交量相关性排名
    # 加权价格: close * 0.7 + vwap * 0.3
    weighted_price = add(multiply(data['close'], 0.7), multiply(data['vwap'], 0.3))
    # 加权价格的1日变化量
    delta_weighted_price = ts_delta(weighted_price, d=1)
    # 变化量与成交量的5日相关性
    corr_delta_price_vol = ts_corr(delta_weighted_price, data['vol'], d=5)
    # 对相关性进行排名
    rank_corr_delta_price_vol = rank(corr_delta_price_vol)

    # 2. 衰减波动率比率的时序排名
    # 短期收益率标准差 (10日)
    std_dev_returns_10 = ts_std_dev(data['returns'], d=10)
    # 长期收益率标准差 (30日)
    std_dev_returns_30 = ts_std_dev(data['returns'], d=30)
    # 波动率比值
    volatility_ratio = divide(std_dev_returns_10, std_dev_returns_30)
    # 5日线性衰减
    decay_volatility_ratio = ts_decay_linear(volatility_ratio, d=5)
    # 对衰减后的比值进行10日时间序列排名
    ts_rank_decay_volatility_ratio = ts_rank(decay_volatility_ratio, d=10)

    # 3. 长期成交额波动率标准化
    # 90日成交额标准差
    std_dev_amount = ts_std_dev(data['amount'], d=90)
    # 分母 (std_dev_amount + 1)
    denominator = add(std_dev_amount, 1)

    # 最终因子计算
    # (rank_corr_delta_price_vol * ts_rank_decay_volatility_ratio) / denominator
    numerator = multiply(rank_corr_delta_price_vol, ts_rank_decay_volatility_ratio)
    factor = divide(numerator, denominator)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
