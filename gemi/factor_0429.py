import inspect
import numpy as np
from operators import rank, ts_delta, log, ts_std_dev, add, multiply, ts_corr, ts_rank, divide, abs, ts_max, ts_min

def factor_0429(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(multiply(ts_delta(close, 5), log(ts_std_dev(returns, 30))), divide(ts_corr(rank(vol), ts_rank(vwap, 20), 10), (abs(ts_max(high, 10) - ts_min(low, 10)) + 1e-6)))))
    中文描述: 本创新性因子 'MomentumReversalVolatility' 旨在识别短期动量和长期反转的复合信号，并结合市场波动率进行调整，以便在价格趋势加速或减缓时捕获潜在的交易机会。该因子融合了参考因子 factor_0361 中的排名和波动率调整思想，factor_0048 的价格变化概念，以及 factor_0089 对价格与成交量关系的捕捉。

    主成分（Momentum component）：`multiply(ts_delta(close, 5), log(ts_std_dev(returns, 30)))`。这部分评估了短期（5天）收盘价变化的动量，并乘以长期（30天）收益率标准差的对数。当短期动量强劲且市场波动率较高时，因子值可能被放大，表明市场处于活跃的趋势中。对收益率标准差取对数是为了平滑极端波动的影响，使其更稳定地反映市场活跃度。

    反转与波动融合项（Reversal-Volatility component）：`divide(ts_corr(rank(vol), ts_rank(vwap, 20), 10), (abs(ts_max(high, 10) - ts_min(low, 10)) + 1e-6))`。这部分旨在捕捉市场情绪的潜在反转信号和日内波动强度。分子计算了成交量排名与VWAP（过去20天的排名）之间的10天相关性。当成交量和VWAP表现出异常协同趋势时，可能预示着价格的转折点。分母则计算了过去10天最高价和最低价的绝对范围（振幅），加上一个极小的常数以避免除以零。分母越大，表示日内波动越剧烈，可能是一个更强的反转信号。这种设计参考了 factor_0361 中VWAP和成交量的结合，以及 factor_0089 中对日内价格范围的关注。

    最终的因子计算是将这两个部分相加，然后进行排名并取负值。`-1 * rank(add(Momentum component, Reversal-Volatility component))`。负排名使得因子值越小（负值越大），表示股票可能处于一个短期动量强劲且同时具有潜在反转特性的状态，或者说，在市场高波动中展现出特定的价格行为，可能暗示着超额收益的机会。

    **应用场景：**
    1. **短期趋势跟随与反转策略：** 因子值极端（例如，非常负）可能表明股票处于强劲的短期趋势中，但同时也存在潜在的反转信号，适合进行短线交易或波段操作。
    2. **高波动市场择时：** 在市场波动率较高时，因子通过对数化波动率进行调整，可以更有效地识别潜在的盈利机会。
    3. **情绪与量价分析：** 结合成交量、VWAP以及日内价格范围等多元数据，该因子可以深入分析市场情绪和资金流向，辅助判断市场转折点。
    4. **作为辅助因子：** 可以与其他基本面或技术因子结合使用，构建更全面的量化投资模型，用于选股或择时。
    """

    # 主成分：短期动量与长期波动率的复合
    # 1. 计算短期收盘价变化 (5天动量)
    delta_close_5 = ts_delta(data['close'], d=5)

    # 2. 计算长期收益率标准差 (30天波动率)
    std_dev_returns_30 = ts_std_dev(data['returns'], d=30)

    # 3. 对长期收益率标准差取自然对数 (平滑波动率)
    log_std_dev_returns = log(std_dev_returns_30)

    # 4. 动量与对数化波动率相乘
    momentum_component = multiply(delta_close_5, log_std_dev_returns)

    # 反转与波动融合项：成交量、VWAP与日内价格范围的协同
    # 5. 对成交量进行排名
    rank_vol = rank(data['vol'])

    # 6. 对VWAP进行时间序列排名 (过去20天)
    ts_rank_vwap = ts_rank(data['vwap'], d=20)

    # 7. 计算成交量排名与VWAP排名之间的相关性 (10天)
    corr_vol_vwap = ts_corr(rank_vol, ts_rank_vwap, d=10)

    # 8. 计算过去10天最高价与最低价的绝对差值 (日内振幅)
    max_high_10 = ts_max(data['high'], d=10)
    min_low_10 = ts_min(data['low'], d=10)
    daily_range = abs(max_high_10 - min_low_10)

    # 引入一个小常数，避免分母为零，同时确保结果不会因极小值而失真
    daily_range_safe = add(daily_range, 1e-6)

    # 9. 相关性除以日内振幅
    reversal_volatility_component = divide(corr_vol_vwap, daily_range_safe)

    # 最终因子：主成分与反转-波动融合项求和并取负排名
    # 10. 将两个组件相加
    combined_factor_value = add(momentum_component, reversal_volatility_component)

    # 11. 对组合值进行排名并取负值
    factor = multiply(-1, rank(combined_factor_value))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
