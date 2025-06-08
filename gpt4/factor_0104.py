import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_delta, multiply, add, divide, ts_decay_linear, ts_delay, ts_std_dev
import numpy as np

def factor_0104(data, **kwargs):
    """
    数学表达式: multiply(ts_decay_linear(rank(ts_delta(add(returns, multiply(divide(ts_delta(vol, 5), ts_delay(vol, 5)), 0.5)), 3)), 5), ts_corr(rank(close), ts_std_dev(low, 10), 10))
    中文描述: 本创新因子旨在捕捉股票在价格动量和成交量变化共同驱动下，结合价格与最低价波动率相关性的短期趋势机会。
    因子主体由两部分乘积构成：
    第一部分是适应性成交量调整后的收益率变化值的线性衰减排名：
    * `ts_delta(add(returns, multiply(divide(ts_delta(vol, 5), ts_delay(vol, 5)), 0.5)), 3)`：这部分融合了收益率的短期变化和成交量相对变化的适应性调整。`returns`是每日收益率，`ts_delta(vol, 5)`是过去5天成交量的变化，`ts_delay(vol, 5)`是5天前的成交量。`divide(ts_delta(vol, 5), ts_delay(vol, 5))`计算了成交量的变化率，这是一种对成交量活跃度的归一化度量，相较于绝对量变，其更能反映资金关注度的变动强度。将其乘以0.5的权重加到`returns`上，形成了一个“成交量适应性调整收益率”。这意味着如果成交量急剧放大（或缩小），其对收益率变化的影响会被放大。然后，计算这个调整后收益率的3天差值，`rank(...)`对其进行全市场排序，`ts_decay_linear(..., 5)`对其进行5日的线性衰减加权。这部分旨在识别那些在成交量变化驱动下，收益率趋势发生积极变化的股票，尤其是当成交量变化暗示了趋势的开始或加速。
    第二部分是收盘价排名与最低价波动率排名之间的相关性：
    * `ts_corr(rank(close), ts_std_dev(low, 10), 10)`：这部分探讨了价格稳定性和潜在的市场底部强度。`rank(close)`反映了收盘价在全市场的相对位置。`ts_std_dev(low, 10)`计算过去10天最低价的标准差，衡量了股价在下跌过程中的波动性或支撑力度。最后，计算`rank(close)`和`ts_std_dev(low, 10)`在过去10天内的相关性。正相关可能意味着收盘价上涨时，最低价的波动也越大，这可能暗示上涨伴随着不确定性或潜在回调压力；负相关则可能意味着收盘价上涨时，最低价波动性反而减小，暗示价格上涨更为坚实或已经企稳。

    **组合效应：**
    本因子将“成交量适应性动量”与“价量关系稳定性”结合。当第一部分的分量值较大（成交量修正后的收益率趋势强劲）且第二部分相关性为负（收盘价上涨与最低价波动性下降，表明上涨的基础稳固，市场底部形成）时，因子值可能更大，预示着股票具有较强的趋势延续性或从震荡中走出。

    **应用场景：**
    1. **趋势追随与反转识别：** 适用于捕捉那些在成交量配合下形成明确价格动量，并未伴随不稳定波动的股票。
    2. **底部确立信号：** 当股票经历长时间底部盘整，成交量开始活跃，收益率趋势向上，且最低价波动收敛时，可能预示着强劲的底部形成和上涨的开始。
    3. **多因子模型拓展：** 作为现有动量和量价因子的创新补充，为策略提供更丰富的维度。

    **参数介绍：**
    - `ts_delta(..., 3)`中的3：表示成交量适应性调整收益率变化的观察窗口期。
    - `ts_decay_linear(..., 5)`中的5：表示线性衰减加权的周期。
    - `ts_delta(vol, 5)`中的5：表示成交量变化率的计算窗口期。
    - `multiply(..., 0.5)`中的0.5：表示成交量变化率对收益率调整的权重。
    - `ts_std_dev(low, 10)`中的10：表示最低价标准差的计算窗口期。
    - `ts_corr(..., 10)`中的10：表示相关性的计算窗口期。
    """

    # 处理ts_delta(vol, 5)出现nan的情况，避免除以0
    data['vol_delta_5'] = ts_delta(data['vol'], 5)
    data['vol_delay_5'] = ts_delay(data['vol'], 5)
    data['vol_change_rate'] = divide(data['vol_delta_5'], data['vol_delay_5'])
    data['vol_change_rate'] = data['vol_change_rate'].replace([np.inf, -np.inf], np.nan)

    # 计算第一部分：适应性成交量调整后的收益率变化值的线性衰减排名
    adjusted_returns = add(data['returns'], multiply(data['vol_change_rate'], 0.5))
    delta_adjusted_returns = ts_delta(adjusted_returns, 3)
    ranked_delta_adjusted_returns = rank(delta_adjusted_returns)
    decayed_ranked_delta_adjusted_returns = ts_decay_linear(ranked_delta_adjusted_returns, 5)

    # 计算第二部分：收盘价排名与最低价波动率排名之间的相关性
    ranked_close = rank(data['close'])
    std_dev_low = ts_std_dev(data['low'], 10)
    correlation_part = ts_corr(ranked_close, std_dev_low, 10)

    # 将两部分相乘得到最终因子值
    factor = multiply(decayed_ranked_delta_adjusted_returns, correlation_part)

    # 清理中间计算列
    data.drop(columns=['vol_delta_5', 'vol_delay_5', 'vol_change_rate'], inplace=True)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
