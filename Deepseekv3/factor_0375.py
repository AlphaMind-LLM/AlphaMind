import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from Deepseekv3.operators import rank, ts_decay_linear, ts_delta, ts_corr, adv, sign, add, multiply

def factor_0375(data, **kwargs):
    """
    数学表达式: ((rank(ts_decay_linear(ts_delta(close, 20), 15)) * sign(ts_corr(adv(vol, 10), high, 10))) + rank(ts_delta(vwap, 5)))
    中文描述: 该因子结合了长期价格动量衰减、成交量与价格相关性和短期vwap变化三个维度。它首先计算20天收盘价变化量的线性衰减排名，捕捉长期趋势的衰减情况。同时，计算10日平均成交量与最高价的相关性并取符号，判断量价配合关系。最后，将短期成交量加权平均价(vwap)的5天变化排名叠加到上述两项，以增强对短期市场情绪的捕捉。该因子可以应用于以下场景：1. 趋势反转预测：通过衰减动量和量价背离信号，寻找潜在的趋势反转点。2. 市场情绪确认：结合vwap变化，辅助判断市场是否对当前价格形成共识。3. 规避系统性风险：在整体市场动量衰减且量价配合出现异常时，降低仓位。
    因子应用场景：
    1. 趋势反转预测：通过衰减动量和量价背离信号，寻找潜在的趋势反转点。
    2. 市场情绪确认：结合vwap变化，辅助判断市场是否对当前价格形成共识。
    3. 规避系统性风险：在整体市场动量衰减且量价配合出现异常时，降低仓位。
    """

    # 1. 计算 ts_delta(close, 20) - 长期价格动量
    delta_close_20 = ts_delta(data['close'], 20)

    # 2. 计算 ts_decay_linear(delta_close_20, 15) - 长期价格动量线性衰减
    decay_delta_close = ts_decay_linear(delta_close_20, 15)

    # 3. 计算 rank(decay_delta_close) - 长期衰减动量排名
    rank_decay_delta = rank(decay_delta_close, rate=2)

    # 4. 计算 adv(vol, 10) - 10日平均成交量
    adv_vol_10 = adv(data['vol'], 10)
    
    # 5. 计算 ts_corr(adv_vol_10, high, 10) - 平均成交量与最高价的相关性
    corr_adv_high = ts_corr(adv_vol_10, data['high'], 10)

    # 6. 计算 sign(corr_adv_high) - 相关性符号
    sign_corr = sign(corr_adv_high)

    # 7. 计算 rank_decay_delta * sign_corr
    term1 = multiply(rank_decay_delta, sign_corr, filter=False)

    # 8. 计算 ts_delta(vwap, 5) - 短期vwap变化
    delta_vwap_5 = ts_delta(data['vwap'], 5)

    # 9. 计算 rank(delta_vwap_5)
    rank_delta_vwap = rank(delta_vwap_5, rate=2)

    # 10. 将两部分相加得到最终因子值
    factor = add(term1, rank_delta_vwap, filter=False)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()