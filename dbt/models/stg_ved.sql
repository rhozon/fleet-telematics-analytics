-- Gasoline-only (ICE) vehicles. Fuel rate in L/h from mass air flow (g/s), corrected by the short and
-- long term fuel trims of bank 1, with stoichiometric air-fuel ratio 14.7 and gasoline density 745 g/L.
select
    r.veh_id,
    r.trip,
    r.veh_id || '-' || r.trip                                  as trip_key,
    r.day_num,
    r.ts_ms / 1000.0                                           as ts_s,
    r.lat, r.lon, r.speed_kmh, r.rpm, r.abs_load, r.oat_c,
    r.maf_gs * 3600.0 / (14.7 * 745.0)
        * (1 + (coalesce(r.stft1, 0) + coalesce(r.ltft1, 0)) / 100.0) as fuel_lph
from read_parquet('{{ var("raw_path") }}') r
join read_parquet('{{ var("vehicles_path") }}') v using (veh_id)
where v.vehicle_type = 'ICE'
  and r.speed_kmh is not null
