-- Road class from GPS alone (no map): median moving speed of all samples that fall in the cell.
select cell,
       count(*)                          as n_samples,
       median(speed_kmh)                 as median_speed,
       case when median(speed_kmh) >= 75 then 'highway'
            when median(speed_kmh) >= 45 then 'arterial'
            else 'local' end             as road_class
from {{ ref('ved_steps') }}
where speed_kmh >= 5
group by cell
having count(*) >= 20
