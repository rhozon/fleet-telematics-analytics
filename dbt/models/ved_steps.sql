with lagged as (
    select *,
        ts_s - lag(ts_s) over w                as dt_s,
        lag(speed_kmh) over w                  as prev_speed,
        lag(fuel_lph) over w                   as prev_fuel,
        -- latest sample 1.5 to 3 s back: samples arrive every 0.1-2 s, so a fixed window
        -- keeps one-sample speed noise from passing for a hard stop
        last_value(speed_kmh) over w3          as back_speed,
        last_value(ts_s) over w3               as back_ts
    from {{ ref('stg_ved') }}
    window w as (partition by trip_key order by ts_s),
           w3 as (partition by trip_key order by ts_s range between 3.0 preceding and 1.5 preceding)
), steps as (
    select *,
        -- increments only between samples at most 5 s apart (gaps are logger dropouts)
        case when dt_s > 0 and dt_s <= 5 then dt_s end                                 as dt_ok,
        (speed_kmh - back_speed) / 3.6 / nullif(ts_s - back_ts, 0)                       as accel_ms2
    from lagged
), flagged as (
    select *,
        dt_ok * (speed_kmh + prev_speed) / 2 / 3600.0                         as dist_km,
        dt_ok * (fuel_lph + prev_fuel) / 2 / 3600.0                           as fuel_l,
        case when speed_kmh < 1 and rpm > 300 then dt_ok else 0 end           as idle_s,
        case when speed_kmh >= 5 then dt_ok else 0 end                        as moving_s,
        case when speed_kmh > {{ var('overspeed_kmh') }} then dt_ok else 0 end as overspeed_s,
        coalesce(accel_ms2 < {{ var('harsh_brake_ms2') }}, false)             as is_brake,
        coalesce(accel_ms2 > {{ var('harsh_accel_ms2') }}, false)             as is_accel,
        coalesce(speed_kmh < 1 and prev_speed >= 1, false)                    as is_stop,
        floor(lat / {{ var('cell_deg_lat') }})::bigint || ':' || floor(lon / {{ var('cell_deg_lon') }})::bigint as cell
    from steps
)
select *,
    -- an event is counted at its onset, so a 3-second hard stop counts once
    is_brake and not coalesce(lag(is_brake) over (partition by trip_key order by ts_s), false) as brake_onset,
    is_accel and not coalesce(lag(is_accel) over (partition by trip_key order by ts_s), false) as accel_onset
from flagged
