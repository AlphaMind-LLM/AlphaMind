import inspect
import numpy as np
from operators import sign, ts_delta, multiply, ts_corr, rank, ts_rank, adv, ts_scale, subtract, add

def factor_0360(data, **kwargs):
    """
    数学表达式: ts_scale(add(multiply(sign(ts_delta(vol, 1)), ts_corr(rank(multiply(high, low)), ts_rank(adv(amount, 60), 8), 10)), subtract(ts_rank(ts_corr(rank(close), rank(adv(vol, 20)), 8), 15), sign(ts_delta(vwap, 1)))))
    中文描述: 本因子旨在捕捉成交量变化方向、短期价格极值与长期成交额趋势之间的协同效应，并结合短期收盘价动量与VWAP动量趋势的背离，为现有的量价和波动率因子提供更深层次的补充。它由两大部分组成，最后进行标准化处理。

    **第一部分（短期量价与长期趋势协同）:** `multiply(sign(ts_delta(vol, 1)), ts_corr(rank(multiply(high, low)), ts_rank(adv(amount, 60), 8), 10))`。
    - `sign(ts_delta(vol, 1))`：计算日成交量的短期（1天）变化方向。正值表示成交量增加，负值表示减少，捕捉短期市场活跃度的爆发或萎缩。
    - `rank(multiply(high, low))`：计算每日最高价与最低价乘积的排名，该乘积可视为衡量当日价格波幅或价格水平的代理，通过排名反映其相对强度。
    - `adv(amount, 60)`：计算过去60天的日均成交额，代表较长期的市场流动性和活跃度。`ts_rank(adv(amount, 60), 8)`则捕捉了这种长期成交额趋势的瞬时排名变化，提供平滑过的动量信息。
    - `ts_corr(rank(multiply(high, low)), ts_rank(adv(amount, 60), 8), 10)`：计算短期价格极值排名（`rank(high * low)`）与长期成交额趋势排名（`ts_rank(adv(amount, 60), 8)`）之间过去10天的相关性。这部分旨在识别短期价格波动与长期资金流动是否协同。当相关性较高时，表示价格高低点与长期成交额变化趋势一致；反之则可能存在背离。
    - 将上述相关性结果乘以`sign(ts_delta(vol, 1))`，使得第一部分因子值不仅反映价格极值与长期成交额趋势的相关性，还融入了短期成交量爆发或萎缩的信息，增强对市场情绪 đột变 的捕捉能力。

    **第二部分（短期动量背离校准）:** `subtract(ts_rank(ts_corr(rank(close), rank(adv(vol, 20)), 8), 15), sign(ts_delta(vwap, 1)))`。
    - `rank(close)`：收盘价排名，反映当日收盘价的相对位置。
    - `adv(vol, 20)`：过去20天的日均成交量。`rank(adv(vol, 20))`对其进行排名，反映中期成交量活跃度。
    - `ts_corr(rank(close), rank(adv(vol, 20)), 8)`：计算收盘价排名与中期成交量排名之间过去8天的相关性，这是一种反映量价健康度的指标。
    - `ts_rank(ts_corr(rank(close), rank(adv(vol, 20)), 8), 15)`：对上述量价相关性进一步进行15天的排名。这部分旨在平滑量价关系趋势，并量化其相对强度，较高值通常表示量价关系协同性较强。
    - `sign(ts_delta(vwap, 1))`：计算VWAP的日变化方向。这是对短期成交均价趋势的简单而直接的度量。
    - 第二部分通过长期的量价关系趋势排名减去短期的VWAP变化方向，旨在捕捉量价趋势与瞬时价格动量之间的背离或协同。例如，如果长期量价趋势排名很高，但短期VWAP方向为负（`sign(ts_delta(vwap, 1))`为-1），则相减结果会变大，可能预示着趋势的动能面临挑战。

    **整体逻辑与创新点：**
    本因子通过将短期瞬时行为（成交量变化方向、价格极值）与长期趋势（长期成交额趋势、量价关系趋势）进行交叉组合和比较，克服了单一因子可能存在的局限性。
    - **结构创新：** 融合了参考因子中对成交量和价格排名相关性的利用，同时引入了价格极值与长期成交额的关联性，以及对短期动量（VWAP）的校准，形成了一个更复杂的量价趋势与波动捕捉框架。
    - **逻辑创新：** 第一部分通过`high * low`这种非直观的价格极值组合，结合`adv(amount, 60)`这种长周期成交额，旨在捕捉市场深层结构的变化，而非仅仅关注简单的价格或成交量百分比变化。第二部分则用量价关系的趋势强度对比VWAP的瞬时方向，进一步细化了对市场动量的判断。
    - **元素组成创新：** 有机结合了`sign`函数捕捉方向、`rank`进行截面比较、`ts_corr`捕捉时序相关性以及`adv`和`ts_rank`对长期趋势的描述，形成了一个多维度的复合信号。

    **应用场景：**
    1. **趋势反转与确认：** 当因子值极端时，可能指示市场情绪的过度延伸，尤其是第一部分高但第二部分揭示动量背离，可能预示着短期趋势的反转。反之，若两者方向一致，则预示趋势将持续。
    2. **识别市场异象：** 可以用于识别价格波动和成交额趋势出现异常关联的股票。例如，成交量萎缩但高低价乘积排名靠前（可能由于剧烈波动），同时量价关系趋势下降而短期VWAP下跌，可能暗示潜在的市场操纵或过度反应。
    3. **多因子模型补充：** 作为现有动量、反转、价值因子的补充，提供更复杂的市场微观结构信息，尤其在捕捉市场情绪变化和早期趋势信号方面具有潜力。适用于寻求更高阿尔法的策略和希望在不同市场环境下都能捕捉到有效信号的投资者。
    """

    # 第一部分：短期量价与长期趋势协同
    # 1.1 计算成交量的1日变化方向
    vol_delta_sign = sign(ts_delta(data['vol'], 1))

    # 1.2 计算 high * low
    high_low_product = multiply(data['high'], data['low'])
    # 1.3 对 high_low_product 进行排名
    rank_high_low_product = rank(high_low_product)

    # 1.4 计算过去60天的平均成交额
    adv_amount_60 = adv(data['amount'], d=60)
    # 1.5 对过去60天平均成交额进行8天排名
    ts_rank_adv_amount_60 = ts_rank(adv_amount_60, d=8)

    # 1.6 计算 rank(high * low) 与 ts_rank(adv(amount, 60), 8) 的10天相关性
    corr_part1 = ts_corr(rank_high_low_product, ts_rank_adv_amount_60, d=10)

    # 1.7 第一部分结果
    part1_result = multiply(vol_delta_sign, corr_part1)

    # 第二部分：短期动量背离校准
    # 2.1 对收盘价进行排名
    rank_close = rank(data['close'])

    # 2.2 计算过去20天的平均成交量
    adv_vol_20 = adv(data['vol'], d=20)
    # 2.3 对过去20天平均成交量进行排名
    rank_adv_vol_20 = rank(adv_vol_20)

    # 2.4 计算 rank(close) 和 rank(adv(vol, 20)) 的8天相关性
    corr_part2 = ts_corr(rank_close, rank_adv_vol_20, d=8)

    # 2.5 对上述相关性进行15天排名
    ts_rank_corr_part2 = ts_rank(corr_part2, d=15)

    # 2.6 计算VWAP的1日变化方向
    vwap_delta_sign = sign(ts_delta(data['vwap'], 1))

    # 2.7 第二部分结果
    part2_result = subtract(ts_rank_corr_part2, vwap_delta_sign)

    # 最终因子：两部分相加并进行标准化
    raw_factor = add(part1_result, part2_result)
    factor = ts_scale(raw_factor)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()