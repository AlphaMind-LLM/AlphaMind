import inspect
import numpy as np
from operators import rank, ts_corr, ts_delta, ts_rank, ts_decay_linear, signed_power, subtract, multiply

def factor_0183(data, **kwargs):
    """
    数学表达式: subtract(rank(ts_decay_linear(ts_corr(ts_delta(close, 1), ts_rank(vol, 5), 10), 8)), ts_rank(signed_power(ts_delta(vwap, 3), 0.5), 15))
    中文描述: AlphaWaveDivergence因子旨在捕捉价格短期变化与成交量结构性变化之间的背离，并结合成交量加权平均价的非线性动量以识别潜在的趋势反转和资金流向变化。该因子分为两部分：
    第一部分 (Alpha Wave): 首先计算收盘价的1日变化量 (ts_delta(close, 1))，反映短期价格波动方向。然后，对成交量进行5日时间序列排名 (ts_rank(vol, 5))，旨在平滑成交量数据并突出其相对强度。接着，计算这两个排名序列在10个周期内的相关性 (ts_corr(ts_delta(close, 1), ts_rank(vol, 5), 10))。最后，对该相关性进行8日线性衰减 (ts_decay_linear(..., 8))，并对衰减后的结果进行全局排名 (rank(...))。这一部分试图量化价格短期变动与成交量动能之间的协同或背离程度，并引入衰减因子以捕捉近期趋势的重要性。
    第二部分 (Divergence Pulse): 计算成交量加权平均价（vwap）的3日变化量 (ts_delta(vwap, 3))，这反映了短期价格重心的移动。对该变化量进行自定义的“增强”处理——通过对变化量取0.5次方并保留原始符号 (signed_power(..., 0.5))，这使得数值较大的变化量在处理后相对更突出，而较小的变化量则相对被压缩，从而放大高波动信号。最后，对处理后的结果进行15日时间序列排名 (ts_rank(..., 15))。这一部分旨在捕捉vwap的非线性动量，寻找资金流入流出的强劲信号。
    最终组合: 将第一部分的结果减去第二部分的结果 (subtract(..., ...))。较高的因子值可能预示着短期价格变化与成交量结构存在协同关系（例如放量上涨或缩量下跌），但价格重心（vwap）的非线性动量相对较弱或出现背离，这可能暗示市场即将迎来反转或调整。简而言之，该因子试图发现那种“表象热闹，里子虚弱”或“表象平静，里子波涛汹涌”的市场状态。
    应用场景：
    1. 短期反转识别：当因子值异常高或低时，可能预示着股票当前趋势的不可持续性，是潜在的反转信号。
    2. 资金流向异动捕捉：结合价格和vwap的动量变化，判断大资金的介入或撤离是否与表象一致。
    3. 辅助择时：可作为多因子模型中的一个组成部分，用于优化入场和出场时机，特别是在高波动市场中。
    4. 交叉验证：可以与传统的动量因子或趋势因子结合使用，进一步验证市场的健康程度。
    参数说明：
    - `ts_delta(close, 1)`: 收盘价1日差分，表示短期价格变化。
    - `ts_rank(vol, 5)`: 成交量5日时间序列排名，平滑并强调相对成交量强度。
    - `ts_corr(..., ..., 10)`: 10日相关性窗口，衡量价格变化与成交量排名的协同度。
    - `ts_decay_linear(..., 8)`: 8日线性衰减，赋予近期数据更高权重。
    - `ts_delta(vwap, 3)`: vwap的3日差分，反映短期价格重心移动。
    - `signed_power(..., 0.5)`: 有符号幂次处理，非线性放大vwap的变化，突出高强度信号。
    - `ts_rank(..., 15)`: 15日时间序列排名，衡量vwap非线性动量的相对强度。
    """

    # Alpha Wave 部分: 捕捉价格变化与成交量结构性变化之间的协同与衰减
    # 1. 计算收盘价1日变化量
    delta_close = ts_delta(data['close'], d=1)
    
    # 2. 对成交量进行5日时间序列排名，平滑成交量并突出其相对强度
    ts_rank_vol = ts_rank(data['vol'], d=5)
    
    # 3. 计算价格变化量与成交量排名之间的10日相关性
    corr_price_vol_rank = ts_corr(delta_close, ts_rank_vol, d=10)
    
    # 4. 对相关性进行8日线性衰减，强调近期相关性
    decayed_corr = ts_decay_linear(corr_price_vol_rank, d=8)
    
    # 5. 对衰减后的相关性进行全局排名
    alpha_wave = rank(decayed_corr)

    # Divergence Pulse 部分: 捕捉vwap的非线性动量
    # 1. 计算vwap的3日变化量
    delta_vwap = ts_delta(data['vwap'], d=3)
    
    # 2. 对vwap变化量进行有符号幂次处理 (0.5次方)，放大高波动信号
    # 注意：signed_power(x, y) 等价于 sign(x) * (abs(x) ** y)
    # 这里y=0.5，对正数是开平方，对负数是其绝对值开平方再取负
    signed_power_delta_vwap = signed_power(delta_vwap, 0.5)
    
    # 3. 对处理后的vwap变化量进行15日时间序列排名
    divergence_pulse = ts_rank(signed_power_delta_vwap, d=15)

    # 最终因子：Alpha Wave 减去 Divergence Pulse
    # 旨在寻找价格和成交量协同性强，但vwap动量相对滞后或出现反转的情况
    factor = subtract(alpha_wave, divergence_pulse)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()