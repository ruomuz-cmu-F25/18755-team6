"""Distinguish low available RAM from exhaustion of Windows commit capacity."""
import ctypes
import os

MIB=1024**2


def commit_headroom_bytes():
    """Return remaining Windows commit capacity in bytes, or None elsewhere.

    Uses psapi.GetPerformanceInfo: (CommitLimit - CommitTotal) * PageSize.
    """
    if os.name!='nt':return None
    from ctypes import wintypes
    class PerformanceInformation(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD)]+[(name,ctypes.c_size_t) for name in
            ['CommitTotal','CommitLimit','CommitPeak','PhysicalTotal','PhysicalAvailable',
             'SystemCache','KernelTotal','KernelPaged','KernelNonpaged','PageSize']]+[
            ('HandleCount',wintypes.DWORD),('ProcessCount',wintypes.DWORD),('ThreadCount',wintypes.DWORD)]
    info=PerformanceInformation();info.cb=ctypes.sizeof(info)
    api=ctypes.WinDLL('psapi',use_last_error=True).GetPerformanceInfo
    api.argtypes=[ctypes.POINTER(PerformanceInformation),wintypes.DWORD]
    api.restype=wintypes.BOOL
    if not api(ctypes.byref(info),info.cb):return None
    return max(0,int(info.CommitLimit-info.CommitTotal)*int(info.PageSize))


def pressure_action(private_bytes,available_bytes,headroom_bytes,private_limit,ram_reserve,
                    strict_ram=False):
    """Decide what a memory guardian should do; None means continue.

    Returns an error message (stop) if the experiment exceeds private_limit or a
    256 MiB critical reserve is reached; returns 'request_pause' when available
    RAM falls below ram_reserve (and, on Windows, commit headroom is also low).
    """
    if private_bytes>private_limit:return 'Experiment memory limit exceeded'
    if strict_ram or headroom_bytes is None:
        if available_bytes<256*MIB:return 'Critical system memory reserve'
        if available_bytes<ram_reserve:return 'request_pause'
    else:
        if headroom_bytes<256*MIB:return 'Critical system commit reserve'
        if available_bytes<ram_reserve and headroom_bytes<1024*MIB:return 'request_pause'
    return None
