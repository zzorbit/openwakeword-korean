param(
    [string]$ProjectRoot = (Join-Path $PSScriptRoot '..'),
    [string]$CacheRoot
)
$ErrorActionPreference = 'Stop'
$kowwProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).ProviderPath
$kowwCacheRoot = if (!$CacheRoot) { Join-Path $kowwProjectRoot 'storage\runtime_cache' }
                 elseif ([IO.Path]::IsPathRooted($CacheRoot)) { $CacheRoot }
                 else { Join-Path $kowwProjectRoot $CacheRoot }
$kowwCacheRoot = [IO.Path]::GetFullPath($kowwCacheRoot)

function Resolve-KowwCacheDirectory {
    param([string]$Path, [hashtable]$Resolved)
    $Path = [IO.Path]::GetFullPath($Path)
    if ($Resolved.ContainsKey($Path)) {
        if (!$Resolved[$Path]) { throw "캐시 경로의 연결이 순환합니다. $Path" }
        return $Resolved[$Path]
    }
    $Resolved[$Path] = $null
    if ($Path -match '(^|[\\/])\.codex([\\/]|$)') { throw '프로젝트 캐시는 .codex 안에 둘 수 없습니다.' }
    $parent = [IO.Path]::GetDirectoryName($Path)
    $directory = if ($parent) { [IO.Path]::Combine((Resolve-KowwCacheDirectory $parent $Resolved), [IO.Path]::GetFileName($Path)) }
                 else { $Path }
    $item = Get-Item -LiteralPath $directory -Force -ErrorAction SilentlyContinue
    if ($item) {
        if (!$item.PSIsContainer) { throw "캐시 경로가 폴더가 아닙니다. $Path" }
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            # Windows PowerShell and PowerShell 7 return different Target types.
            $target = @($item.Target)[0]
            if ($target) {
                if (![IO.Path]::IsPathRooted($target)) { $target = [IO.Path]::Combine([IO.Path]::GetDirectoryName($directory), $target) }
                $directory = Resolve-KowwCacheDirectory $target $Resolved
            }
            try {
                $entries = [IO.Directory]::EnumerateFileSystemEntries($directory).GetEnumerator()
                try { [void]$entries.MoveNext() } finally { $entries.Dispose() }
            } catch {
                throw "캐시 연결 대상에 접근할 수 없습니다. $Path (-CacheRoot로 사용 가능한 폴더를 지정하세요.)"
            }
        }
    }
    $Resolved[$Path] = $directory
    return $directory
}
$kowwCachePaths = @{
    KOWW_CACHE_ROOT = $kowwCacheRoot
    HF_HOME = (Join-Path $kowwCacheRoot 'huggingface')
    HF_HUB_CACHE = (Join-Path $kowwCacheRoot 'huggingface\hub')
    HUGGINGFACE_HUB_CACHE = (Join-Path $kowwCacheRoot 'huggingface\hub')
    HF_XET_CACHE = (Join-Path $kowwCacheRoot 'huggingface\xet')
    TORCH_HOME = (Join-Path $kowwCacheRoot 'torch')
    XDG_CACHE_HOME = (Join-Path $kowwCacheRoot 'xdg')
    TORCHINDUCTOR_CACHE_DIR = (Join-Path $kowwCacheRoot 'torchinductor')
    TRITON_CACHE_DIR = (Join-Path $kowwCacheRoot 'triton')
    CUDA_CACHE_PATH = (Join-Path $kowwCacheRoot 'cuda')
    TORCH_EXTENSIONS_DIR = (Join-Path $kowwCacheRoot 'torch_extensions')
    NUMBA_CACHE_DIR = (Join-Path $kowwCacheRoot 'numba')
    PIP_CACHE_DIR = (Join-Path $kowwCacheRoot 'pip')
    TMP = (Join-Path $kowwCacheRoot 'tmp')
    TEMP = (Join-Path $kowwCacheRoot 'tmp')
    TMPDIR = (Join-Path $kowwCacheRoot 'tmp')
}
$kowwResolvedCachePaths = @{}
foreach ($kowwCacheDirectory in $kowwCachePaths.Values) {
    $null = Resolve-KowwCacheDirectory $kowwCacheDirectory $kowwResolvedCachePaths
}
foreach ($kowwCacheDirectory in $kowwCachePaths.Values) {
    New-Item -ItemType Directory -Path $kowwCacheDirectory -Force | Out-Null
}
foreach ($kowwCacheEntry in $kowwCachePaths.GetEnumerator()) {
    [Environment]::SetEnvironmentVariable($kowwCacheEntry.Key, $kowwCacheEntry.Value, 'Process')
}
Write-Output "프로젝트 캐시: $kowwCacheRoot (현재 PowerShell과 자식 프로세스에만 적용)"
