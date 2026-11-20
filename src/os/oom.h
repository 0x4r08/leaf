#pragma once

namespace leaf::os {

// Make this process the preferred OOM victim so a memory spike kills the
// engine (or a build/test child) instead of the desktop or the harness.
// Strips --no-oom-sacrifice from argv when present.
void install_oom_guard(int & argc, char ** argv);

}  // namespace leaf::os
