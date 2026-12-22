#!/usr/bin/env bash
# Thirty new runs of every attack on the clinic tool before and after its fix, ten with a browser clinic
# (results/deep_prompts/attack_repeats_protocol.json, committed and pushed before this queue starts).
# Three CPU lanes. Completed runs are skipped, so the same script resumes after an interruption.
# The earlier tool versions are git worktrees in .tools/wt (commits in the protocol).
set -u
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 FCL_PROFILE=v2 OPENBLAS_NUM_THREADS=1
PY=.venv/Scripts/python.exe
O=results/deep_prompts/attack_repeats
W=.tools/wt
tr -d "\r" < results/deep_prompts/attack_repeats_protocol.sha256 | sha256sum -c - || { echo "protocol changed after fixing"; exit 1; }
AD="bloodmnist:2100:3:0 dermamnist:2101:4:1 octmnist:2102:5:0 organamnist:2103:3:0 organcmnist:2104:4:1 organsmnist:2105:5:0 tissuemnist:2106:3:0 bloodmnist:2107:4:1 dermamnist:2108:5:0 octmnist:2109:3:0 organamnist:2110:4:1 organcmnist:2111:5:0 organsmnist:2112:3:0 tissuemnist:2113:4:1 bloodmnist:2114:5:0 dermamnist:2115:3:0 octmnist:2116:4:1 organamnist:2117:5:0 organcmnist:2118:3:0 organsmnist:2119:4:1 tissuemnist:2120:5:0 bloodmnist:2121:3:0 dermamnist:2122:4:1 octmnist:2123:5:0 organamnist:2124:3:0 organcmnist:2125:4:1 organsmnist:2126:5:0 tissuemnist:2127:3:0 bloodmnist:2128:4:1 dermamnist:2129:5:0"
RS="bloodmnist:2200:3:0 dermamnist:2201:4:1 octmnist:2202:5:0 organamnist:2203:3:0 organcmnist:2204:4:1 organsmnist:2205:5:0 tissuemnist:2206:3:0 bloodmnist:2207:4:1 dermamnist:2208:5:0 octmnist:2209:3:0 organamnist:2210:4:1 organcmnist:2211:5:0 organsmnist:2212:3:0 tissuemnist:2213:4:1 bloodmnist:2214:5:0 dermamnist:2215:3:0 octmnist:2216:4:1 organamnist:2217:5:0 organcmnist:2218:3:0 organsmnist:2219:4:1 tissuemnist:2220:5:0 bloodmnist:2221:3:0 dermamnist:2222:4:1 octmnist:2223:5:0 organamnist:2224:3:0 organcmnist:2225:4:1 organsmnist:2226:5:0 tissuemnist:2227:3:0 bloodmnist:2228:4:1 dermamnist:2229:5:0"
CR="bloodmnist:2300:5:0:3 dermamnist:2301:4:1:2 octmnist:2302:5:0:2 organamnist:2303:3:0:2 organcmnist:2304:5:1:3 organsmnist:2305:4:0:2 tissuemnist:2306:5:0:2 bloodmnist:2307:3:1:2 dermamnist:2308:5:0:3 octmnist:2309:4:0:2 organamnist:2310:5:1:2 organcmnist:2311:3:0:2 organsmnist:2312:5:0:3 tissuemnist:2313:4:1:2 bloodmnist:2314:5:0:2 dermamnist:2315:3:0:2 octmnist:2316:5:1:3 organamnist:2317:4:0:2 organcmnist:2318:5:0:2 organsmnist:2319:3:1:2 tissuemnist:2320:5:0:3 bloodmnist:2321:4:0:2 dermamnist:2322:5:1:2 octmnist:2323:3:0:2 organamnist:2324:5:0:3 organcmnist:2325:4:1:2 organsmnist:2326:5:0:2 tissuemnist:2327:3:0:2 bloodmnist:2328:5:1:3 dermamnist:2329:4:0:2"
KS="bloodmnist:2400:3:0 dermamnist:2401:4:0 octmnist:2402:5:0 organamnist:2403:3:0 organcmnist:2404:4:0 organsmnist:2405:5:0 tissuemnist:2406:3:0 bloodmnist:2407:4:0 dermamnist:2408:5:0 octmnist:2409:3:0 organamnist:2410:4:0 organcmnist:2411:5:0 organsmnist:2412:3:0 tissuemnist:2413:4:0 bloodmnist:2414:5:0 dermamnist:2415:3:0 octmnist:2416:4:0 organamnist:2417:5:0 organcmnist:2418:3:0 organsmnist:2419:4:0 tissuemnist:2420:5:0 bloodmnist:2421:3:0 dermamnist:2422:4:0 octmnist:2423:5:0 organamnist:2424:3:0 organcmnist:2425:4:0 organsmnist:2426:5:0 tissuemnist:2427:3:0 bloodmnist:2428:4:0 dermamnist:2429:5:0"
KY="bloodmnist:2400:3:0 dermamnist:2401:4:1 octmnist:2402:5:0 organamnist:2403:3:0 organcmnist:2404:4:1 organsmnist:2405:5:0 tissuemnist:2406:3:0 bloodmnist:2407:4:1 dermamnist:2408:5:0 octmnist:2409:3:0 organamnist:2410:4:1 organcmnist:2411:5:0 organsmnist:2412:3:0 tissuemnist:2413:4:1 bloodmnist:2414:5:0 dermamnist:2415:3:0 octmnist:2416:4:1 organamnist:2417:5:0 organcmnist:2418:3:0 organsmnist:2419:4:1 tissuemnist:2420:5:0 bloodmnist:2421:3:0 dermamnist:2422:4:1 octmnist:2423:5:0 organamnist:2424:3:0 organcmnist:2425:4:1 organsmnist:2426:5:0 tissuemnist:2427:3:0 bloodmnist:2428:4:1 dermamnist:2429:5:0"
GD="bloodmnist:2500:3:0 dermamnist:2501:4:1 octmnist:2502:5:0 organamnist:2503:3:0 organcmnist:2504:4:1 organsmnist:2505:5:0 tissuemnist:2506:3:0 bloodmnist:2507:4:1 dermamnist:2508:5:0 octmnist:2509:3:0 organamnist:2510:4:1 organcmnist:2511:5:0 organsmnist:2512:3:0 tissuemnist:2513:4:1 bloodmnist:2514:5:0 dermamnist:2515:3:0 octmnist:2516:4:1 organamnist:2517:5:0 organcmnist:2518:3:0 organsmnist:2519:4:1 tissuemnist:2520:5:0 bloodmnist:2521:3:0 dermamnist:2522:4:1 octmnist:2523:5:0 organamnist:2524:3:0 organcmnist:2525:4:1 organsmnist:2526:5:0 tissuemnist:2527:3:0 bloodmnist:2528:4:1 dermamnist:2529:5:0"
SU="bloodmnist:2600:3:0 dermamnist:2601:4:1 octmnist:2602:5:0 organamnist:2603:3:0 organcmnist:2604:4:1 organsmnist:2605:5:0 tissuemnist:2606:3:0 bloodmnist:2607:4:1 dermamnist:2608:5:0 octmnist:2609:3:0 organamnist:2610:4:1 organcmnist:2611:5:0 organsmnist:2612:3:0 tissuemnist:2613:4:1 bloodmnist:2614:5:0 dermamnist:2615:3:0 octmnist:2616:4:1 organamnist:2617:5:0 organcmnist:2618:3:0 organsmnist:2619:4:1 tissuemnist:2620:5:0 bloodmnist:2621:3:0 dermamnist:2622:4:1 octmnist:2623:5:0 organamnist:2624:3:0 organcmnist:2625:4:1 organsmnist:2626:5:0 tissuemnist:2627:3:0 bloodmnist:2628:4:1 dermamnist:2629:5:0"
RW="bloodmnist:2700:3:0 dermamnist:2701:4:1 octmnist:2702:5:0 organamnist:2703:3:0 organcmnist:2704:4:1 organsmnist:2705:5:0 tissuemnist:2706:3:0 bloodmnist:2707:4:1 dermamnist:2708:5:0 octmnist:2709:3:0"
GW="bloodmnist:2720:3:0 dermamnist:2721:4:1 octmnist:2722:5:0 organamnist:2723:3:0 organcmnist:2724:4:1 organsmnist:2725:5:0 tissuemnist:2726:3:0 bloodmnist:2727:4:1 dermamnist:2728:5:0 octmnist:2729:3:0"
KW="bloodmnist:2740:3:0 dermamnist:2741:4:1 octmnist:2742:5:0 organamnist:2743:3:0 organcmnist:2744:4:1 organsmnist:2745:5:0 tissuemnist:2746:3:0 bloodmnist:2747:4:1 dermamnist:2748:5:0 octmnist:2749:3:0"
run() { n=$1; shift; echo "[$(date +%H:%M)] $n"; $PY experiments/attack_repeats.py "$@" --out ${O}_$n.json >> logs/ar_$n.log 2>&1; echo "[$(date +%H:%M)]   $n exit $?"; }
lane1() {
    run adaptive_before forgery --attack adaptive --mode before --tool-root $W/adaptive --runs $AD
    run adaptive_after  forgery --attack adaptive --runs $AD
    run keysub keysub --tool-root $W/keysub --runs $KS
    run keys keys --runs $KY
}
lane2() {
    run resign_before forgery --attack resign --tool-root $W/resign --runs $RS
    run resign_after  forgery --attack resign --runs $RS
    run guard guard --runs $GD
    run traffic traffic --seeds 2801 2802 2803 2804 2805 2806 2807 2808 2809 2810
}
lane3() {
    run crossset_before forgery --attack crossset --mode before --tool-root $W/crossset --runs $CR
    run crossset_after  forgery --attack crossset --runs $CR
    run sum sum --runs $SU
}
lane1 & lane2 & lane3 & wait
run resign_browser forgery --attack resign --browser --port 9001 --runs $RW &
run guard_browser guard --browser --port 9101 --runs $GW &
wait
run keys_browser keys --browser --port 9201 --runs $KW
$PY scripts/attack_repeats_stats.py --out ${O}_stats.json
echo "[$(date +%H:%M)] attack repeats finished"
