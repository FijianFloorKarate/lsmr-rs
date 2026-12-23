//! Large-buffer allocation helper.
//!
//! On Linux with transparent huge pages in `madvise` mode, first-touch page
//! faults dominate the cost of filling a freshly allocated multi-megabyte
//! buffer (often > 5 ms per 10 MB on virtual machines). Like NumPy, we
//! advise the kernel to back large buffers with huge pages before writing
//! them. Elsewhere this is a plain `Vec::with_capacity`.

/// Buffers smaller than this are left alone (NumPy uses the same 4 MiB cut).
#[cfg(target_os = "linux")]
const HUGEPAGE_MIN_BYTES: usize = 4 << 20;
#[cfg(target_os = "linux")]
const HUGEPAGE_SIZE: usize = 2 << 20;

/// `Vec::with_capacity(len)` with a huge-page hint for large buffers.
pub(crate) fn vec_with_capacity<T>(len: usize) -> Vec<T> {
    let v: Vec<T> = Vec::with_capacity(len);
    #[cfg(target_os = "linux")]
    {
        let bytes = len.saturating_mul(std::mem::size_of::<T>());
        if bytes >= HUGEPAGE_MIN_BYTES {
            let start = v.as_ptr() as usize;
            let lo = start.div_ceil(HUGEPAGE_SIZE) * HUGEPAGE_SIZE;
            let hi = (start + bytes) / HUGEPAGE_SIZE * HUGEPAGE_SIZE;
            if hi > lo {
                // SAFETY: [lo, hi) lies inside the allocation owned by `v`;
                // MADV_HUGEPAGE is purely advisory and never changes the
                // contents or validity of the mapping. Errors are ignored.
                unsafe {
                    libc::madvise(lo as *mut libc::c_void, hi - lo, libc::MADV_HUGEPAGE);
                }
            }
        }
    }
    v
}

/// `vec![value; len]` with a huge-page hint for large buffers.
pub(crate) fn vec_filled<T: Clone>(value: T, len: usize) -> Vec<T> {
    let mut v = vec_with_capacity(len);
    v.resize(len, value);
    v
}

/// Copy a slice into a new (huge-page hinted) `Vec`.
#[cfg(feature = "python")]
pub(crate) fn vec_from_slice<T: Clone>(src: &[T]) -> Vec<T> {
    let mut v = vec_with_capacity(src.len());
    v.extend_from_slice(src);
    v
}
