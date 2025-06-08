import inspect
import numpy as np
from operators import ts_rank, ts_decay_linear, ts_delta, ts_corr, signed_power, ts_delay, rank, ts_std_dev, ts_sum, log, multiply, subtract

def factor_0400(data, **kwargs):
    """
    数学表达式: (-1 * ts_rank(ts_decay_linear(ts_delta(ts_corr(high, vol, 5), 3), 7), 5) * signed_power(ts_delay(rank(ts_std_dev(returns, 10)), 3), 2) * (ts_sum(log(amount), 20) - ts_sum(log(amount), 5)))
    中文描述: SwingMomentumAlpha 因子旨在捕捉市场在价格波动、量价关系和资金流向上的复合动态。该因子构建于以下几个创新点和核心机制：

    1. **量价协调性与衰减动量：** 因子第一部分 `ts_rank(ts_decay_linear(ts_delta(ts_corr(high, vol, 5), 3), 7), 5)` 测量了量价高度相关性变化的短期动量和衰减效应。首先，计算过去5天最高价和成交量的相关性 (`ts_corr(high, vol, 5)`)，这反映了量价协同程度。接着，计算其3日差分 (`ts_delta(..., 3)`)，以捕捉相关性变化的速度。然后，对这个变化速度进行7日线性衰减处理 (`ts_decay_linear(..., 7)`)，使得近期变化的影响更大，远期影响逐渐减弱。最后，对其进行5日时间排名 (`ts_rank(..., 5)`)，将这种衰减后的量价协同变化动量进行标准化，以衡量其在近期历史上的相对强度。

    2. **滞后波动率排名与幂次放大：** 因子第二部分 `signed_power(ts_delay(rank(ts_std_dev(returns, 10)), 3), 2)` 考察了股价波动的滞后影响和其非线性特征。计算过去10天收益率的标准差 (`ts_std_dev(returns, 10)`)，衡量近期收益率的波动性。对其进行排名 (`rank(...)`)，获取相对波动水平。重要的是，我们引入了3日滞后 (`ts_delay(..., 3)`)，认为市场对波动率的反应可能存在延迟，并使用带符号的平方 `signed_power(..., 2)` 对其进行放大处理，使得极端波动率的影响更为显著，同时保留波动率的方向性信息（尽管标准差本身是正的，但若此部分用于与其他负向因子相乘，signed_power可以在数学上保持一致性或引入非线性修正）。

    3. **资金流入/流出中期趋势：** 最后一部分 `(ts_sum(log(amount), 20) - ts_sum(log(amount), 5))` 通过比较长期和短期的对数成交额总和来揭示资金流向的潜在趋势。`log(amount)` 平滑了成交额的极端值并关注其变化比例。`ts_sum(log(amount), 20)` 代表过去20天的累积对数成交额，反映中期资金动态；`ts_sum(log(amount), 5)` 代表过去5天的累积对数成交额，反映短期资金动态。两者的差值可以指示资金是加速流入（若差值为正，短期资金流入速度快于中期）还是加速流出（若差值为负），或者资金动能在减弱。

    最终因子值是上述三部分的乘积，并取负值。负号的引入使得因子值越小（负值越大）时，信号越强，可能表明：
    - 量价协同关系在快速变化，且这种变化具有持续性，可能预示着趋势的加强或反转。
    - 滞后的波动率信号和短期资金流向结合，捕捉市场在经历高波动后可能出现的变化，以及资金的推波助澜。
    - 资金流向呈现出从中期累积向短期累积的加速态势，预示着市场活力的增强或减弱。

    **创新点：**
    - **综合性衰减动量：** 将量价相关性的变化速度与线性衰减、时间排名相结合，更精细地刻画市场短期敏感性。
    - **滞后非线性波动率：** 引入滞后处理和 `signed_power` 函数，对波动率的影响进行非线性放大和时间错位捕捉，以模拟市场对风险释放或机会酝酿的延迟反应。
    - **对数资金流动态势：** 通过对数成交额的长期与短期累积差值，更敏感地捕捉资金净流入/流出加速或减速的细微变化，而非简单的资金量。

    **应用场景：**
    1. **趋势反转与延续：** 当因子值极端时，可能指示当前趋势的加速（与量价动量一致）或潜在反转（如果资金流向或波动率发出相反信号）。
    2. **市场情绪监控：** 通过量价关系、波动率和资金流向的动态组合，更全面地评估市场热度、风险偏好和资金活跃度。
    3. **多因素策略构建：** 作为核心因子，可与其他基本面、估值或技术因子结合，构建更鲁棒的复合策略。
    """
    
    # Part 1: Decayed Volume-Price Correlation Momentum
    # ts_corr(high, vol, 5)
    corr_high_vol = ts_corr(data['high'], data['vol'], 5)
    # ts_delta(ts_corr(high, vol, 5), 3)
    delta_corr = ts_delta(corr_high_vol, 3)
    # ts_decay_linear(ts_delta(ts_corr(high, vol, 5), 3), 7)
    decayed_delta_corr = ts_decay_linear(delta_corr, 7)
    # ts_rank(ts_decay_linear(ts_delta(ts_corr(high, vol, 5), 3), 7), 5)
    part1 = ts_rank(decayed_delta_corr, 5)

    # Part 2: Delayed and Powered Volatility Rank
    # ts_std_dev(returns, 10)
    std_returns = ts_std_dev(data['returns'], 10)
    # rank(ts_std_dev(returns, 10))
    rank_std_returns = rank(std_returns)
    # ts_delay(rank(ts_std_dev(returns, 10)), 3)
    delayed_rank_std = ts_delay(rank_std_returns, 3)
    # signed_power(ts_delay(rank(ts_std_dev(returns, 10)), 3), 2)
    part2 = signed_power(delayed_rank_std, 2)

    # Part 3: Log Amount Flow Trend
    # log(amount)
    log_amount = log(data['amount'])
    # ts_sum(log(amount), 20)
    sum_log_amount_20 = ts_sum(log_amount, 20)
    # ts_sum(log(amount), 5)
    sum_log_amount_5 = ts_sum(log_amount, 5)
    # (ts_sum(log(amount), 20) - ts_sum(log(amount), 5))
    part3 = subtract(sum_log_amount_20, sum_log_amount_5)

    # Final Factor Calculation
    # (-1 * Part1 * Part2 * Part3)
    factor = multiply(multiply(multiply(-1, part1), part2), part3)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
