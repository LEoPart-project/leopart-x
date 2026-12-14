// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "common.h"

NB_MODULE(cpp, m)
{
  m.doc() = "LEoPart-x C++ interface";

  leopart_wrappers::particles(m);
  leopart_wrappers::generation(m);
  leopart_wrappers::io(m);
  leopart_wrappers::transfer(m);
  leopart_wrappers::forms(m);
  leopart_wrappers::advect(m);
  leopart_wrappers::relocate(m);
}
