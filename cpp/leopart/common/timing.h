// Copyright (c) 2020-2023 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <dolfinx/common/Timer.h>
#include <string>

namespace leopart::utils
{

/// A timer of a section of a function that is entered many times: it
/// runs only between resume() and stop(). A stopped timer registers
/// nothing when destroyed, so it is flushed, also on a throw.
class SectionTimer
{
public:
  explicit SectionTimer(const std::string& name) : _timer(name)
  {
    _timer.stop();
  }
  ~SectionTimer()
  {
    _timer.stop();
    _timer.flush();
  }
  void resume() { _timer.resume(); }
  void stop() { _timer.stop(); }

private:
  dolfinx::common::Timer<> _timer;
};
} // namespace leopart::utils
