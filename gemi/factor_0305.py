import inspect
import numpy as np
from operators import rank, ts_decay_linear, ts_delta, sign, ts_corr, multiply, subtract

def factor_0305(data, **kwargs):
    """
    数学表达式: (rank(ts_decay_linear(ts_delta(vwap, 7) - ts_delta(close, 14), 8.5)) * sign(ts_delta(vol, 1)) * -1 * ts_corr(close, vol, 10))
    描述: VolPriceDisparity因子旨在捕捉量价变化之间的深层次背离与协同效应，以预测潜在的价格反转。该因子融合了价格动能、成交量方向以及量价相关性三个核心维度。第一部分，'price_momentum_signal'，通过计算VWAP短期变化（例如7日）与收盘价中期变化（例如14日）的差值，并对其应用线性衰减排名，来识别价格动能的微妙转折点。如果VWAP在短期内表现强势而收盘价在中期呈现弱势，这种差异可能预示着积累或派发阶段，具备反转潜力。第二部分，'volume_direction_signal'，则直接捕捉成交量的日度变化方向，正值表示放量，负值表示缩量，零表示持平。第三部分，'volume_price_correlation'，评估了收盘价与成交量在过去10天的相关性，这有助于判断当前趋势的健康程度，高正相关可能意味着趋势的延续，而低或负相关可能暗示趋势的疲软或反转。最终因子值是将'price_momentum_signal'的排名、'volume_direction_signal'和'volume_price_correlation'三者相乘后的负数。高因子值（例如，'price_momentum_signal'排名较低，指向价格即将反转向上，且'volume_direction_signal'和'volume_price_correlation'的乘积为正，表示量价协同或支持当前趋势，但价格动能已显现反转迹象）可能预示着短期上涨机会。低因子值则反之。该因子特别适用于寻找价格与成交量活动之间存在复杂关系的股票，捕捉量价背离、吸筹出货阶段，或者在趋势末期寻找反转点，优化收益/风险比。
    上下文关联：
    - 参考因子 factor_0212.py: 借鉴其价格与VWAP差异的思路，并结合线性衰减排名捕捉反转信号。
    - 参考因子 factor_0011.py: 借鉴其成交量方向的判断，并将其融入到新的复合因子中。
    - 参考因子 factor_0013.py: 借鉴其引入价格与成交量相关性作为判断趋势健康度的维度。
    - 参考因子 factor_0053.py: 启发了对日内价格细微行为的关注，虽公式未直接采用，但“价格波动与开盘收盘关系比例”的思路由我们的VWAP和Close的Delta差异来体现。
    创新点：
    - 引入VWAP与Close的"交叉期"Delta差异：通过对比VWAP短期Delta与Close中期Delta，捕捉不同时间尺度上价格变化的深层驱动。
    - 结合三维信息：将价格动能反转信号、成交量方向和量价相关性有机结合，形成复合判断逻辑，而非简单叠加。
    - 乘法复合：不同于简单的加减运算，通过乘法将各项指标的影响进行加权和联动，使得只有当所有条件都"协同"指向某种信号时，因子才会给出强信号，增加了因子的逻辑深度。
    - 双重负号调控：通过外部的-1乘子和内部rank的负数，灵活控制因子方向，使其高值对应预期的交易信号（例如买入）。
    应用场景:
    1. 捕捉短期反转机会：适用于追求短期交易利润，寻找价格即将发生反转的股票。
    2. 量价背离策略：识别价格与成交量活动存在潜在背离的股票，例如，价格下跌但成交量萎缩，可能预示下跌动能衰竭。
    3. 辅助趋势判断：结合量价相关性，帮助判断当前趋势的强弱和可持续性。
    4. 作为多因子模型输入：贡献独特的量价关系信息，提升模型预测能力。
    """

    # 第一部分：价格动能反转信号 (price_momentum_signal)
    # ts_delta(vwap, 7) - ts_delta(close, 14)
    vwap_delta_7 = ts_delta(data['vwap'], d=7)
    close_delta_14 = ts_delta(data['close'], d=14)
    price_diff_delta = subtract(vwap_delta_7, close_delta_14)

    # ts_decay_linear(price_diff_delta, 8.5)
    decayed_price_signal = ts_decay_linear(price_diff_delta, d=8.5)

    # rank(decayed_price_signal)
    rank_price_momentum = rank(decayed_price_signal, rate=2)

    # 第二部分：成交量方向信号 (volume_direction_signal)
    # sign(ts_delta(vol, 1))
    vol_delta_1 = ts_delta(data['vol'], d=1)
    sign_vol_delta = sign(vol_delta_1)

    # 第三部分：量价相关性 (volume_price_correlation)
    # ts_corr(close, vol, 10)
    corr_close_vol = ts_corr(data['close'], data['vol'], d=10)
    
    # 最终因子表达式: (rank(price_momentum_signal) * sign(vol_direction_signal) * -1 * volume_price_correlation)
    # 组合三部分信号
    # multiply(rank_price_momentum, sign_vol_delta)
    temp_factor = multiply(rank_price_momentum, sign_vol_delta)
    # multiply(temp_factor, -1)
    temp_factor = multiply(temp_factor, -1)
    # multiply(temp_factor, corr_close_vol)
    factor = multiply(temp_factor, corr_close_vol)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
