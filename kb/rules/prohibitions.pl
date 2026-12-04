/*  Rule family: prohibitions (QCVN 41:2024 art. 22 + appendix B) and the
    mandatory-direction signs that imply prohibitions (art. 32 + D.1a).

    forbids(+Action, +Veh, +Ctx, -S, -T): sign S forbids Action for Veh in Ctx
    with truth T (true or unknown).

    clears(+Action, +Veh, +Ctx, -S, -Why): sign S restricts Action in general
    but does not forbid it here; Why names the check that failed. These are
    the proofs behind a "yes" answer.
*/

:- multifile leaf/1.
:- discontiguous leaf/1.

% A prohibitory sign forbids an action for its vehicle classes, unless excepted,
% restricted by its plates, or out of force (time window, day parity, scope).
forbids(Action, Veh, Ctx, S, T) :-
    scene_sign(S, Code),
    effective_prohibits(S, Code, Action, Specs),
    cite(r_prohibition),
    applies(S, Code, Specs, Veh, Ctx, T).

% A sign that bars entering a road also bars going straight past it: going straight in the
% direction the sign faces is entering the road it guards (QCVN 41 B.2 "đi vào theo chiều đặt
% biển", B.3 "đi qua"; train_202). Owner, 2026-12-04, after a live test ("Can cars go straight
% here?" under P.103a got "yes"). An interpretation: it shows in the proof and isn't a law citation.
forbids(go_straight, Veh, Ctx, S, T) :-
    scene_sign(S, Code),
    effective_prohibits(S, Code, enter, Specs),
    \+ effective_prohibits(S, Code, go_straight, _),
    cite(r_prohibition),
    cite(r_entry_ban_covers_straight),
    applies(S, Code, Specs, Veh, Ctx, T).

% A mandatory-direction sign (R.301 family) forbids the directions it does not list.
forbids(Action, Veh, Ctx, S, T) :-
    direction_action(Action),
    scene_sign(S, Code),
    direction_sign(Code),
    \+ only_direction(Code, Action),
    catalog_sign(Code, _, _, _),
    cite(r_mandatory_direction),
    applies(S, Code, [spec(vehicle, [])], Veh, Ctx, T).

% An R.301 sign lists the only directions allowed, and a U-turn is not among them on R.301a-f
% (D.1a: "các xe chỉ được đi thẳng" ...; R.301a placed after a junction: "cấm rẽ trái và quay đầu").
% R.301g and R.301h allow it in so many words ("được phép quay đầu xe"). Owner, 2026-12-04: the
% rules answered "yes" to a U-turn under every R.301 sign. An interpretation for R.301b-f.
forbids(u_turn, Veh, Ctx, S, T) :-
    scene_sign(S, Code),
    direction_sign(Code),
    \+ u_turn_allowed(Code),
    catalog_sign(Code, _, _, _),
    cite(r_mandatory_direction),
    cite(r_r301_no_u_turn),
    applies(S, Code, [spec(vehicle, [])], Veh, Ctx, T).


% With a lane asked about, a lane open only to other vehicles (P.127c, R.412,
% R.415a) forbids entering it.
forbids(enter, Veh, Ctx, S, T) :-
    Ctx = ctx(_, _, Lane),
    integer(Lane),
    lane_block(Veh, Lane, Ctx, S, T).

% Zones and places (kb/rules/zones.pl, phase 4.5): expressway entry and stopping, pick-up points.
forbids(Action, Veh, Ctx, S, T) :-
    zone_forbids(Action, Veh, Ctx, S, T).

% Phase 4.8 (kb/rules/fixes48.pl): with no lane asked about, R.415a closes its lanes to a motor
% vehicle it shows on no lane (D.16 a).
forbids(enter, Veh, Ctx, S, T) :-
    Ctx = ctx(_, _, Lane),
    \+ integer(Lane),
    board_forbids(Veh, S, T).

% Phase 4.7 (scene v6, kb/rules/signals47.pl): an R.411 board whose lane arrows were read forbids,
% on the lane asked about, the directions its arrows don't show there (D.13).
forbids(Action, _Veh, Ctx, S, T) :-
    Ctx = ctx(_, _, Lane),
    integer(Lane),
    r411_forbids(Action, Lane, S, T).

% ---- why a sign that concerns the action does not forbid it

clears(Action, Veh, Ctx, S, Why) :-
    zone_clears(Action, Veh, Ctx, S, Why).

clears(enter, Veh, Ctx, S, Why) :-             % phase 4.8: R.415a (D.16 a)
    Ctx = ctx(_, _, Lane),
    \+ integer(Lane),
    board_clears(Veh, S, Why).

clears(Action, Veh, Ctx, S, Why) :-
    scene_sign(S, Code),
    effective_prohibits(S, Code, Action, Specs),
    cite(r_prohibition),
    assess(S, Code, Specs, Veh, Ctx, Checks),
    first_false(Checks, Why).

clears(go_straight, Veh, Ctx, S, Why) :-       % the entry ban above, where it doesn't apply
    scene_sign(S, Code),
    effective_prohibits(S, Code, enter, Specs),
    \+ effective_prohibits(S, Code, go_straight, _),
    cite(r_prohibition),
    cite(r_entry_ban_covers_straight),
    assess(S, Code, Specs, Veh, Ctx, Checks),
    first_false(Checks, Why).

clears(Action, Veh, Ctx, S, Why) :-
    direction_action(Action),
    scene_sign(S, Code),
    direction_sign(Code),
    catalog_sign(Code, _, _, _),
    cite(r_mandatory_direction),
    direction_check(Code, Action, T0),
    assess(S, Code, [spec(vehicle, [])], Veh, Ctx, Checks),
    first_false([direction-T0|Checks], Why).

clears(enter, Veh, Ctx, S, Why) :-
    Ctx = ctx(_, _, Lane),
    integer(Lane),
    lane_clears(Veh, Lane, Ctx, S, Why).

clears(u_turn, Veh, Ctx, S, Why) :-            % the R.301 U-turn ban above, where it doesn't apply
    scene_sign(S, Code),
    direction_sign(Code),
    \+ u_turn_allowed(Code),
    catalog_sign(Code, _, _, _),
    cite(r_mandatory_direction),
    cite(r_r301_no_u_turn),
    assess(S, Code, [spec(vehicle, [])], Veh, Ctx, Checks),
    first_false(Checks, Why).

clears(Action, _Veh, Ctx, S, Why) :-           % phase 4.7: R.411 arrows (D.13)
    Ctx = ctx(_, _, Lane),
    integer(Lane),
    r411_clears(Action, Lane, S, Why).

%!  direction_check(+Code, +Action, -T) is det.  true = the sign forbids this direction.
direction_check(Code, Action, false) :-
    only_direction(Code, Action).
direction_check(Code, Action, true) :-
    \+ only_direction(Code, Action).

%!  unrelated_sign(+Action, -S) is nondet.
%   A prohibitory or mandatory sign that does not concern Action at all. Used to
%   explain a "yes" when no sign in the scene concerns the action.
unrelated_sign(Action, S) :-
    scene_sign(S, Code),
    catalog_sign(Code, Cat, _, _),
    restricting_category(Cat),
    \+ effective_prohibits(S, Code, Action, _),
    \+ ( Action == go_straight, effective_prohibits(S, Code, enter, _) ),
    \+ ( Action == u_turn, direction_sign(Code), \+ u_turn_allowed(Code) ),
    \+ ( direction_sign(Code), direction_action(Action) ).

%!  effective_prohibits(+S, +Code, ?Action, -Specs) is nondet.
%   What sign S prohibits: the catalog entry, unless a non-standard (local) plate
%   says otherwise. A local plate's actions and vehicles replace the sign's own;
%   the proof shows the plate text and is marked as not in QCVN 41.
effective_prohibits(S, Code, Action, Specs) :-
    \+ local_plate(S, _),
    prohibits(Code, Action, Specs).
effective_prohibits(S, Code, Action, Specs) :-
    local_plate(S, _),
    cite(r_non_standard_plate_not_in_qcvn41),
    local_action_of(S, Code, Action),
    local_specs(S, Code, Action, Specs).

local_action_of(S, _, Action) :-
    local_action(S, Action).
local_action_of(S, Code, Action) :-
    \+ local_action(S, _),
    prohibits(Code, Action, _).

leaf(local_specs(_, _, _, _)).
local_specs(S, Code, Action, Specs) :-
    findall(Sp, local_vehicle(S, Sp), Local),
    (   Local \== [] -> Specs = Local
    ;   prohibits(Code, Action, Specs) -> true
    ;   findall(Sp, ( prohibits(Code, _, Ss), member(Sp, Ss) ), Specs0), sort(Specs0, Specs)
    ).

restricting_category(prohibitory).
restricting_category(mandatory).

%!  u_turn_allowed(+Code): an R.301 sign that allows a U-turn in so many words (D.1a).
u_turn_allowed(r301g).
u_turn_allowed(r301h).
