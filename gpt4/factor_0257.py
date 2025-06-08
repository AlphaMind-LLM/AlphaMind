import inspect
import numpy as np
from operators import rank, ts_corr, ts_delta, ts_rank, ts_decay_linear, signed_power, subtract, divide, add, multiply, sign

def factor_0257(data, **kwargs):
    # Momentum-Volume Synergistic Signal 部分
    # 1. 计算收盘价5日变化量
    delta_close_5 = ts_delta(data['close'], d=5)
    
    # 2. 对成交量进行10日时间序列排名
    ts_rank_vol_10 = ts_rank(data['vol'], d=10)
    
    # 3. 计算价格变化量与成交量排名之间的15日相关性
    corr_price_vol_rank = ts_corr(delta_close_5, ts_rank_vol_10, d=15)
    
    # 4. 计算vwap的7日变化量和close的7日变化量，并取符号
    delta_vwap_7 = ts_delta(data['vwap'], d=7)
    delta_close_7 = ts_delta(data['close'], d=7)
    sign_vwap_close_delta = sign(add(delta_vwap_7, delta_close_7))
    
    # 5. 合成价格-成交量协同信号 (相关性 * 价格重心方向符号)
    synergistic_signal = multiply(corr_price_vol_rank, sign_vwap_close_delta)
    
    # 6. 计算开盘价与收盘价比率的短期反转信号
    open_close_ratio = divide(data['open'], data['close'])
    one_minus_ratio = subtract(1.0, open_close_ratio)
    decayed_open_close_signal = ts_decay_linear(one_minus_ratio, d=10)
    
    # 7. 将合成信号和衰减后的开盘价/收盘价信号相加，并进行全局排名
    momentum_volume_signal = rank(add(synergistic_signal, decayed_open_close_signal))

    # Enhanced VWAP Momentum Pulse 部分
    # 1. 计算vwap的3日变化量
    delta_vwap_3 = ts_delta(data['vwap'], d=3)
    
    # 2. 对vwap变化量进行0.75次方有符号幂次处理
    signed_power_delta_vwap = signed_power(delta_vwap_3, 0.75)
    
    # 3. 对处理后的vwap变化量进行20日时间序列排名
    enhanced_vwap_pulse = ts_rank(signed_power_delta_vwap, d=20)

    # 最终因子：Momentum-Volume Synergistic Signal 减去 Enhanced VWAP Momentum Pulse
    factor = subtract(momentum_volume_signal, enhanced_vwap_pulse)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()