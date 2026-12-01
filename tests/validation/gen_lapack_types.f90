! Generates the 21 LAPACK DDRVEV matrix types (TESTING/EIG/ddrvev.f, via the
! TESTING/MATGEN generators DLATME/DLATMS/DLATMR) for given orders, and writes
! them to one binary file per order, in the format of bench/cpu_ref_bench.cpp:
!   int32 n, int32 count, count*n*n float64 (column-major)
! plus a CSV with one line per matrix: index,type,rep,anorm.
! The type table, the ANORM choices and the generator calls are copied from
! ddrvev.f (lines 463-710); the seed chains from (0,0,0,1) and is carried
! across types and repetitions, so the output is deterministic.
!
! Build:  gfortran -O2 -o gen_lapack_types gen_lapack_types.f90 libmatgen.a \
!               $LAPACK_REF_DIR/lib/liblapack.a $LAPACK_REF_DIR/lib/libblas.a
!         (libmatgen.a = ar of TESTING/MATGEN/d*.f compiled with gfortran -O2;
!          see scripts/run_dense_validation.sh)
! Run:    gen_lapack_types OUTDIR REPS n1 [n2 ...]
program gen_lapack_types
  implicit none
  integer, parameter :: maxtyp = 21
  integer :: ktype(maxtyp), kmagn(maxtyp), kmode(maxtyp), kconds(maxtyp)
  data ktype / 1, 2, 3, 5*4, 4*6, 6*6, 3*9 /
  data kmagn / 3*1, 1, 1, 1, 2, 3, 4*1, 1, 1, 1, 1, 2, 3, 1, 2, 3 /
  data kmode / 3*0, 4, 3, 1, 4, 4, 4, 3, 1, 5, 4, 3, 1, 5, 5, 5, 4, 3, 1 /
  data kconds / 3*0, 5*0, 4*1, 6*2, 3*0 /
  double precision, external :: dlamch
  character(len=256) :: outdir, arg, fname
  integer :: reps, iarg, nargs, n, jtype, rep, itype, imode, iinfo, jcol, idumma(1), cnt, unitb, unitc
  integer :: iseed(4)
  double precision :: ulp, ulpinv, unfl, ovfl, rtulpi, anorm, cond, conds
  character(len=1) :: adum(1)
  double precision, allocatable :: a(:,:), work(:)
  integer, allocatable :: iwork(:)

  nargs = command_argument_count()
  if (nargs < 3) then
    write(*,*) 'usage: gen_lapack_types OUTDIR REPS n1 [n2 ...]'
    stop 2
  end if
  call get_command_argument(1, outdir)
  call get_command_argument(2, arg); read(arg,*) reps
  unfl = dlamch('Safe minimum'); ovfl = 1.0d0/unfl
  ulp = dlamch('Precision'); ulpinv = 1.0d0/ulp
  rtulpi = 1.0d0/sqrt(ulp)
  iseed = (/ 0, 0, 0, 1 /)
  do iarg = 3, nargs
    call get_command_argument(iarg, arg); read(arg,*) n
    allocate(a(n,n), work(10*n+10), iwork(n+10))
    write(fname,'(a,"/lapack_types_n",i0,".bin")') trim(outdir), n
    open(newunit=unitb, file=trim(fname), access='stream', form='unformatted', status='replace')
    write(fname,'(a,"/lapack_types_n",i0,".csv")') trim(outdir), n
    open(newunit=unitc, file=trim(fname), status='replace')
    write(unitc,'(a)') 'index,type,rep,anorm'
    write(unitb) n, reps*maxtyp
    cnt = 0
    do rep = 1, reps
      do jtype = 1, maxtyp
        itype = ktype(jtype); imode = kmode(jtype)
        select case (kmagn(jtype))
        case (1); anorm = 1.0d0
        case (2); anorm = ovfl*ulp
        case default; anorm = unfl*ulpinv
        end select
        a = 0.0d0
        iinfo = 0
        cond = ulpinv
        select case (itype)
        case (1)
        case (2)
          do jcol = 1, n; a(jcol,jcol) = anorm; end do
        case (3)
          do jcol = 1, n
            a(jcol,jcol) = anorm
            if (jcol > 1) a(jcol,jcol-1) = 1.0d0
          end do
        case (4)
          call dlatms(n, n, 'S', iseed, 'S', work, imode, cond, anorm, 0, 0, 'N', a, n, work(n+1), iinfo)
        case (5)
          call dlatms(n, n, 'S', iseed, 'S', work, imode, cond, anorm, n, n, 'N', a, n, work(n+1), iinfo)
        case (6)
          if (kconds(jtype) == 1) then
            conds = 1.0d0
          else if (kconds(jtype) == 2) then
            conds = rtulpi
          else
            conds = 0.0d0
          end if
          adum(1) = ' '
          call dlatme(n, 'S', iseed, work, imode, cond, 1.0d0, adum, 'T', 'T', 'T', work(n+1), 4, &
                      conds, n, n, anorm, a, n, work(2*n+1), iinfo)
        case (7)
          call dlatmr(n, n, 'S', iseed, 'S', work, 6, 1.0d0, 1.0d0, 'T', 'N', work(n+1), 1, 1.0d0, &
                      work(2*n+1), 1, 1.0d0, 'N', idumma, 0, 0, 0.0d0, anorm, 'NO', a, n, iwork, iinfo)
        case (8)
          call dlatmr(n, n, 'S', iseed, 'S', work, 6, 1.0d0, 1.0d0, 'T', 'N', work(n+1), 1, 1.0d0, &
                      work(2*n+1), 1, 1.0d0, 'N', idumma, n, n, 0.0d0, anorm, 'NO', a, n, iwork, iinfo)
        case (9)
          call dlatmr(n, n, 'S', iseed, 'N', work, 6, 1.0d0, 1.0d0, 'T', 'N', work(n+1), 1, 1.0d0, &
                      work(2*n+1), 1, 1.0d0, 'N', idumma, n, n, 0.0d0, anorm, 'NO', a, n, iwork, iinfo)
          if (n >= 4) then
            a(1:2, 1:n) = 0.0d0
            a(3:n-1, 1) = 0.0d0
            a(3:n-1, n-1:n) = 0.0d0
            a(n, 1:n) = 0.0d0
          end if
        case (10)
          call dlatmr(n, n, 'S', iseed, 'N', work, 6, 1.0d0, 1.0d0, 'T', 'N', work(n+1), 1, 1.0d0, &
                      work(2*n+1), 1, 1.0d0, 'N', idumma, n, 0, 0.0d0, anorm, 'NO', a, n, iwork, iinfo)
        end select
        if (iinfo /= 0) then
          write(*,*) 'generator failed', iinfo, n, jtype
          stop 1
        end if
        write(unitb) a
        write(unitc,'(i0,",",i0,",",i0,",",es24.16)') cnt, jtype, rep, anorm
        cnt = cnt + 1
      end do
    end do
    close(unitb); close(unitc)
    deallocate(a, work, iwork)
  end do
end program
