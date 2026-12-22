---
type: Decision Record
title: UI and devmode decisions
description: Why the tabbed UI and the devmode tab work the way they do.
tags: [ui, devmode, decisions]
timestamp: 2026-10-21T00:00:00Z
---

## One tabbed window; devmode becomes a tab (2026-07-07)

The standalone devmode event loop and hand-written panel were removed. Every CPU
command is a tab sharing one working config. Source: "Fable UI" series
(`a9e9eff` to `c1bd7a9`), `ff65360`.

## Single job runner, tab bar locked while busy (2026-07-07)

One background job at a time; switching tabs mid-job could deliver a result to
the wrong tab. Source: `10766f1`.

## Sliders widen, never clamp (2026-07-07)

The UI shouldn't cap light values. Ranges are typical editing ranges and widen
to contain the current or typed value. Source: `a181787`. (The 179 deg collector
beam blowout came from this freedom; see
[lighting model decisions](../lighting-model/decisions.md).)

## Devmode Save is a true round-trip (2026-07-03)

`config_writer` had been dropping car brightness, grade, stars, heat haze and
`region_name`. A dirty-set stops an untouched re-render from flattening the
sodium/LED pool mix. Source: `5f22400`.

## Built-in color picker (2026-07-09)

pygame-gui's `UIColourPickerDialog` over a custom wheel; no alpha; adding and
removing palette colors stays TOML-only. Source: devmode color-tools spec.

## Scale marker transverse at x = 30 (2026-10-18)

The default devmode camera looks down +X, so a car-length line along X would
collapse to a point. 4.7 m is the midpoint of common car lengths. Source:
plan-04.

## One G-buffer per camera move in preview (2026-07-04)

The base frame and the haze depth map share one raycast. The per-frame pass
signature couldn't carry it, so `get_preview_passes_warp` was removed. Source:
`494abf6`.
