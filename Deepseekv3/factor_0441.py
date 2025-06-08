import inspect
from Deepseekv3.operators import rank, ts_decay_linear, ts_corr, ts_delta, subtract, signed_power, log, adv

def factor_0441(data, **kwargs):
    # 1. 计算adv60
    adv60_val = adv(data['vol'], d=60)

    # 2. 对adv60取对数
    log_adv60 = log(adv60_val)

    # 3. 计算ts_delta(log(adv60), 5)
    delta_log_adv60 = ts_delta(log_adv60, d=5)

    # 4. 计算ts_corr(returns, ts_delta(log(adv60), 5), 10.5)
    corr_returns_delta_adv = ts_corr(data['returns'], delta_log_adv60, d=10.5)

    # 5. 计算ts_decay_linear(corr_returns_delta_adv, 16.2)
    decay_corr_returns_delta_adv = ts_decay_linear(corr_returns_delta_adv, d=16.2)

    # 6. 计算subtract(close, open)
    close_minus_open = subtract(data['close'], data['open'])

    # 7. 计算signed_power(subtract(close, open), 2)
    signed_power_close_minus_open = signed_power(close_minus_open, 2.0)

    # 8. 计算ts_decay_linear(signed_power(subtract(close, open), 2), 7.8)
    decay_signed_power_close_minus_open = ts_decay_linear(signed_power_close_minus_open, d=7.8)

    # 9. 计算subtract(decay_corr_returns_delta_adv, decay_signed_power_close_minus_open)
    intermediate_result = subtract(decay_corr_returns_delta_adv, decay_signed_power_close_minus_open)

    # 10. 计算rank(intermediate_result)
    ranked_result = rank(intermediate_result, rate=2)

    # 11. 乘以-1
    factor = ranked_result * -1

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()