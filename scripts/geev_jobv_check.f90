! Reference DGEEV with and without eigenvectors: are WR, WI and INFO bit-identical for n <= 75?
! 15,000 generated matrices of orders 1 to 75 (uniform, badly scaled, sparse, diagonal plus rank one, integer).
! Build against reference LAPACK 3.12.1 compiled with -ffp-contract=off:
!   gfortran -O2 -ffp-contract=off scripts/geev_jobv_check.f90 $LAPACK_REF_DIR/lib/liblapack.a $LAPACK_REF_DIR/lib/libblas.a
program geev_jobv
  use iso_fortran_env, only: int64, real64
  implicit none
  integer, parameter :: nmax = 75
  real(real64), allocatable :: a(:,:), b(:,:), work(:), vl(:,:), vr(:,:)
  real(real64) :: wr1(nmax), wi1(nmax), wr2(nmax), wi2(nmax), u, q(1)
  integer :: n, rep, kind, i, j, info1, info2, lw1, lw2, total, diff, idum(8), pairs
  idum = 0
  total = 0
  diff = 0
  call random_seed(size=pairs)
  block
    integer, allocatable :: seed(:)
    allocate(seed(pairs))
    seed = 20261203
    call random_seed(put=seed)
  end block
  do n = 1, nmax
    allocate(a(n,n), b(n,n), vl(n,n), vr(n,n))
    do kind = 1, 5
      do rep = 1, 40
        call random_number(a)
        a = 2*a - 1
        if (kind == 2) then          ! badly scaled
          do j = 1, n
            do i = 1, n
              a(i,j) = a(i,j) * 10.0_real64**(mod(i,13) - mod(j,13))
            end do
          end do
        else if (kind == 3) then     ! sparse, so that balancing permutes
          do j = 1, n
            do i = 1, n
              call random_number(u)
              if (u < 0.85_real64) a(i,j) = 0
            end do
          end do
        else if (kind == 4) then     ! diagonal plus rank one
          call random_number(wr1(1:n))
          call random_number(wi1(1:n))
          do j = 1, n
            do i = 1, n
              a(i,j) = -wr1(i) * wi1(j)
              if (i == j) a(i,j) = a(i,j) - i
            end do
          end do
        else if (kind == 5) then     ! integer entries: exact zeros and repeated eigenvalues
          a = anint(a)
        end if
        b = a
        call dgeev('N', 'N', n, b, n, wr1, wi1, vl, n, vr, n, q, -1, info1)
        lw1 = int(q(1))
        allocate(work(lw1))
        b = a
        call dgeev('N', 'N', n, b, n, wr1, wi1, vl, n, vr, n, work, lw1, info1)
        deallocate(work)
        call dgeev('V', 'V', n, b, n, wr2, wi2, vl, n, vr, n, q, -1, info2)
        lw2 = int(q(1))
        allocate(work(lw2))
        b = a
        call dgeev('V', 'V', n, b, n, wr2, wi2, vl, n, vr, n, work, lw2, info2)
        deallocate(work)
        total = total + 1
        if (info1 /= info2 .or. any(transfer(wr1(1:n), [0_int64], n) /= transfer(wr2(1:n), [0_int64], n)) &
            .or. any(transfer(wi1(1:n), [0_int64], n) /= transfer(wi2(1:n), [0_int64], n))) diff = diff + 1
      end do
    end do
    deallocate(a, b, vl, vr)
  end do
  print '(a,i0,a,i0)', 'matrices ', total, '  differing between JOBV=N and JOBV=V: ', diff
end program geev_jobv
