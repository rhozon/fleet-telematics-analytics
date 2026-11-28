with s as (
    select s.*, coalesce(c.road_class, 'local') as road_class
    from {{ ref('ved_steps') }} s left join {{ ref('road_cells') }} c using (cell)
), daily_oat as (
    -- outside temperature is logged by fewer than half the cars: use the fleet median of the day
    select floor(day_num)::int as day, median(oat_c) as oat_day from s where oat_c between -40 and 50 group by 1
)
select
    trip_key,
    any_value(veh_id)                                   as veh_id,
    any_value(trip)                                     as trip,
    min(day_num)                                        as day_num,
    floor(min(day_num))::int                            as day,
    sum(dt_ok) / 60.0                                   as duration_min,
    sum(dist_km)                                        as dist_km,
    sum(fuel_l)                                         as fuel_l,
    count(fuel_lph)::double / count(*)                  as fuel_coverage,
    100 * sum(fuel_l) / nullif(sum(dist_km), 0)         as l_per_100km,
    100 * count(*) filter (where brake_onset) / nullif(sum(dist_km), 0) as harsh_brake_per_100km,
    100 * count(*) filter (where accel_onset) / nullif(sum(dist_km), 0) as harsh_accel_per_100km,
    sum(idle_s) / nullif(sum(dt_ok), 0)                 as idle_share,
    sum(overspeed_s) / nullif(sum(moving_s), 0)         as overspeed_share,
    stddev_samp(speed_kmh) filter (where speed_kmh >= 5)
        / nullif(avg(speed_kmh) filter (where speed_kmh >= 5), 0) as speed_cv,
    3600 * sum(dist_km) / nullif(sum(dt_ok), 0)         as mean_speed_kmh,
    count(*) filter (where is_stop) / nullif(sum(dist_km), 0) as stops_per_km,
    avg(rpm) filter (where speed_kmh >= 5)              as rpm_moving,
    avg(abs_load) filter (where speed_kmh >= 5)         as load_moving,
    coalesce(sum(dt_ok) filter (where road_class = 'highway'), 0) / nullif(sum(dt_ok), 0)  as share_highway,
    coalesce(sum(dt_ok) filter (where road_class = 'arterial'), 0) / nullif(sum(dt_ok), 0) as share_arterial,
    any_value(d.oat_day)                                as oat_day
from s left join daily_oat d on floor(s.day_num)::int = d.day
group by trip_key
