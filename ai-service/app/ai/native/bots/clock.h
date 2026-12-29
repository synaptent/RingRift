// The time a program may use on the clock, however busy the computer is.
#pragma once
#include <chrono>
static const auto STARTED = std::chrono::steady_clock::now();
static double WALL = 0;  // seconds, 0: no limit
// True when this part of the time is gone: the search then goes on with what it has.
static inline bool rush(double part = 1) {
    return WALL > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - STARTED).count() > part * WALL;
}
