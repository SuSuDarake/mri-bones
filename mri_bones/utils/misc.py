# Copyright 2024 adakri
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#     http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from dataclasses import dataclass


from decorator import decorator
from line_profiler import LineProfiler

# From https://gist.github.com/kylegibson/6583590
@decorator
def profile_each_line(func, *args, **kwargs):
    profiler = LineProfiler()
    profiled_func = profiler(func)
    try:
        profiled_func(*args, **kwargs)
    finally:
        profiler.print_stats()

def modules_aesthetic_wrapper(func):
    # Create terminal blocks for better output
    def wrap(*args, **kwargs):
        print()
        print(f"Executing {func.__name__} bloc")
        print("##################################################################")
        ret = func(*args, **kwargs)
        print("##################################################################")
        print()
        # return args
        return ret
    return wrap

def exception_handle(func):
    # Report stack traces
    def wrap(self,*args, **kwargs):
        try:
            # Run inference
            ret = func(self, *args, **kwargs)
        except Exception:
            import traceback
            print("-------------------------------------")
            print(f"Subject is skipped.")
            print("CAUSE:")
            print(traceback.format_exc())
            print("CONTINUING :)")
            ret = False
            print("-------------------------------------")
            
        # return args
        return ret
    return wrap

def chunks(lst, n):
    """Yield successive n-sized chunks from lst."""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]
        
@dataclass
class _job:
    sequence_id: str
    gender: str
    
    