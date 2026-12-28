# Changelog

All notable changes to this project are documented in this file. The release bot
writes each version's section from the commits (Conventional Commits) and the hand-written
Unreleased section.

<!-- markdownlint-disable MD013 -->

## Unreleased

## 0.1.16 - 2026-12-28

### Dependencies

- update dependency sphinx-autodoc-typehints to <3.17.14

## 0.1.15 - 2026-12-21

### Dependencies

- update dependency qrcode to v8.3.1
- update all patch dependencies
- update dependency tqdm to v4.70.2
- update dependency sphinx-autodoc-typehints to <3.17.13

## 0.1.14 - 2026-12-14

### Dependencies

- update dependency sphinx-autodoc-typehints to <3.17.11
- update dependency langchain-core to v1.9.1
- update dependency myst-parser to v5
- update dependency faiss-cpu to v1.16.1
- update all non-major dependencies
- update dependency opencv-contrib-python to v5
- update dependency sphinx to v9

## 0.1.13 - 2026-11-23

### Dependencies

- update dependency pydantic to v2.14.4

## 0.1.12 - 2026-11-16

### Fixed

- 0.1.11 was tagged but not published: its logging tests failed under pytest 9.1, which
  stopped the release before PyPI. This version publishes its changes, with the tests fixed.

## 0.1.11 - 2026-11-09

### Dependencies

- update dependency pydantic to v2.14.3
- update dependency pytest-asyncio to v1.4.1.post1
- update dependency pytest-benchmark to v5.3.1
- update all patch dependencies
- update dependency langchain-core to v1.6.13
- update dependency sphinx-autodoc-typehints to <3.13.11
