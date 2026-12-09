#include "pressure_policy.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    q4_pressure_config c = {.capacity_slots = 1000, .floor_slots = 40, .warn_fraction = 0.25, .regrow_step = 0.10, .regrow_interval_s = 2.0};
    char err[200];
    assert(q4_pressure_config_check(&c, err, sizeof err) == 0);
    q4_pressure_config bad = c; bad.floor_slots = 2000; assert(q4_pressure_config_check(&bad, err, sizeof err));
    bad = c; bad.warn_fraction = 1.0; assert(q4_pressure_config_check(&bad, err, sizeof err));
    bad = c; bad.regrow_interval_s = 0; assert(q4_pressure_config_check(&bad, err, sizeof err));
    q4_pressure_policy p; q4_pressure_policy_init(&p, &c, 0);
    bool tr; size_t active = 1000;
    assert(q4_pressure_policy_target(&p, Q4_PRESSURE_NORMAL, 1.0, active, &tr) == 1000 && !tr);
    size_t t = q4_pressure_policy_target(&p, Q4_PRESSURE_WARN, 2.0, active, &tr); assert(tr && t == 750);
    active = t;
    t = q4_pressure_policy_target(&p, Q4_PRESSURE_WARN, 2.5, active, &tr); assert(!tr && t == 750);   /* idempotent */
    t = q4_pressure_policy_target(&p, Q4_PRESSURE_CRITICAL, 3.0, active, &tr); assert(tr && t == 40);
    active = t;
    t = q4_pressure_policy_target(&p, Q4_PRESSURE_WARN, 4.0, active, &tr); assert(tr && t == 40);       /* CRITICAL->WARN holds, never regrows */
    t = q4_pressure_policy_target(&p, Q4_PRESSURE_NORMAL, 5.0, active, &tr); assert(tr && t == 40);    /* first regrow one interval later */
    t = q4_pressure_policy_target(&p, Q4_PRESSURE_NORMAL, 6.9, active, &tr); assert(!tr && t == 40);
    t = q4_pressure_policy_target(&p, Q4_PRESSURE_NORMAL, 7.0, active, &tr); assert(t == 140); active = t;
    t = q4_pressure_policy_target(&p, Q4_PRESSURE_NORMAL, 7.5, active, &tr); assert(t == 140);
    for (double now = 9.0; active < 1000; now += 2.0) { t = q4_pressure_policy_target(&p, Q4_PRESSURE_NORMAL, now, active, &tr); assert(t > active && t <= 1000); active = t; }
    assert(active == 1000);
    /* floor above the warn keep */
    c.floor_slots = 900; q4_pressure_policy_init(&p, &c, 0); t = q4_pressure_policy_target(&p, Q4_PRESSURE_WARN, 1, 1000, &tr); assert(t == 900);
    /* tiny capacity */
    q4_pressure_config s = {.capacity_slots = 2, .floor_slots = 1, .warn_fraction = 0.9, .regrow_step = 0.01, .regrow_interval_s = 1};
    q4_pressure_policy_init(&p, &s, 0); t = q4_pressure_policy_target(&p, Q4_PRESSURE_WARN, 1, 2, &tr); assert(t == 1);
    /* script */
    q4_pressure_script sc; assert(!q4_pressure_script_parse("30:warn,70:normal,#200:critical", &sc, err, sizeof err) && sc.count == 3);
    q4_pressure_level l;
    assert(!q4_pressure_script_poll(&sc, 29.9, 1000, &l));
    assert(q4_pressure_script_poll(&sc, 30.0, 0, &l) && l == Q4_PRESSURE_WARN);
    assert(!q4_pressure_script_poll(&sc, 69.0, 0, &l));
    assert(q4_pressure_script_poll(&sc, 71.0, 0, &l) && l == Q4_PRESSURE_NORMAL);
    assert(!q4_pressure_script_poll(&sc, 71.0, 199, &l));
    assert(q4_pressure_script_poll(&sc, 71.0, 200, &l) && l == Q4_PRESSURE_CRITICAL);
    assert(!q4_pressure_script_poll(&sc, 1e9, 1e9, &l));
    const char *badscripts[] = {"", "30", "30:", "30:loud", "x:warn", "#1.5:warn", "-1:warn", "30:warn,", "30:warn,,40:normal", "30:warnx", "#:warn", "nan:warn", "1:warn 2:normal"};
    for (unsigned i = 0; i < sizeof badscripts / sizeof *badscripts; ++i) assert(q4_pressure_script_parse(badscripts[i], &sc, err, sizeof err) != 0);
    assert(!q4_pressure_script_parse("0.5:WARN,#3:Normal", &sc, err, sizeof err) && sc.count == 2);
    puts("policy ok");
    return 0;
}
