# Groundedness review (manual)

For every non-refused answer: split it into factual claims and mark each one S (supported by a cited passage), U (unsupported) or W (contradicted / wrong). Also mark whether the answer is correct against the gold answer. Filled in by hand, not by an LLM.

## q01 (single_passage)

**Question:** What happens if I call Path.unlink() on a file that doesn't exist, and how can I avoid the error?

**Answer:** If you call Path.unlink() on a file that doesn't exist, a FileNotFoundError is raised by default. To avoid this error, you can set the missing_ok parameter to True when calling Path.unlink().

**Gold:** By default it raises FileNotFoundError; pass missing_ok=True to ignore it.

**Cited passages:**

- `python.pathlib.086` pathlib.Path.unlink() (https://docs.python.org/3.14/library/pathlib.html#pathlib.Path.unlink)

> pathlib.Path.unlink(missing_ok=False)
> 
> Remove this file or symbolic link.  If the path points to a directory,
> use Path.rmdir instead.
> 
> If missing_ok is false (the default), FileNotFoundError is
> raised if the path does not exist.
> 
> If missing_ok is true, FileNotFoundError exceptions will be
> ignored (same behavior as the POSIX `rm -f` command).
> 
> Changed in version 3.8:
> The missing_ok parameter was added.

| claim | S / U / W | note |
|---|---|---|
|  |  |  |

Correct vs gold: ☐ yes ☐ partly ☐ no

## q03 (single_passage)

**Question:** On Windows, what happens if I call Path.rename() and the target path already exists?

**Answer:** On Windows, if the target path already exists, a FileExistsError will be raised when calling Path.rename().

**Gold:** FileExistsError is raised.

**Cited passages:**

- `python.pathlib.082` pathlib.Path.rename() (https://docs.python.org/3.14/library/pathlib.html#pathlib.Path.rename)

> pathlib.Path.rename(target)
> 
> Rename this file or directory to the given target, and return a new
> Path instance pointing to target.  On Unix, if target exists
> and is a file, it will be replaced silently if the user has permission.
> On Windows, if target exists, FileExistsError will be raised.
> target can be either a string or another path object:
> 
> >>> p = Path('foo')
> >>> p.open('w').write('some text')
> 9
> >>> target = Path('bar')
> >>> p.rename(target)
> PosixPath('bar')
> >>> target.open().read()
> 'some text'
> 
> The target path may be absolute or relative. Relative paths are interpreted
> relative to the current working directory, not the directory of the
> Path object.
> 
> It is implemented in terms of os.rename and gives the same guarantees.
> 
> Changed in version 3.8:
> Added return value, return the new Path instance.

| claim | S / U / W | note |
|---|---|---|
|  |  |  |

Correct vs gold: ☐ yes ☐ partly ☐ no

## q04 (single_passage)

**Question:** Does dataclasses.replace() call __post_init__ on the new object?

**Answer:** The newly returned object is created by calling the __init__ method of the dataclass, which also ensures that if __post_init__ is present, it is called on the new object.

**Gold:** Yes. The new object is created by calling the dataclass's __init__, so __post_init__ is also called if present.

**Cited passages:**

- `python.dataclasses.016` dataclasses.replace() (https://docs.python.org/3.14/library/dataclasses.html#dataclasses.replace)

> dataclasses.replace(obj, /, **changes)
> 
> Creates a new object of the same type as obj, replacing
> fields with values from changes.  If obj is not a Data
> Class, raises TypeError.  If keys in changes are not
> field names of the given dataclass, raises TypeError.
> 
> The newly returned object is created by calling the __init__
> method of the dataclass.  This ensures that
> __post_init__, if present, is also called.
> 
> Init-only variables without default values, if any exist, must be
> specified on the call to replace so that they can be passed to
> __init__ and __post_init__.
> 
> It is an error for changes to contain any fields that are
> defined as having `init=False`.  A ValueError will be raised
> in this case.
> 
> Be forewarned about how `init=False` fields work during a call to
> replace.  They are not copied from the source object, but
> rather are initialized in __post_init__, if they're
> initialized at all.  It is expected that `init=False` fields will
> be rarely and judiciously used.  If they are used, it might be wise
> to have alternate class constructors, or perhaps a custom
> replace (or similarly named) method which handles instance
> copying.
> 
> Dataclass instances are also supported by generic function copy.replace.

| claim | S / U / W | note |
|---|---|---|
|  |  |  |

Correct vs gold: ☐ yes ☐ partly ☐ no

## q05 (single_passage)

**Question:** What error do I get if I use @dataclass(slots=True) on a class that already defines __slots__?

**Answer:** If you use the @dataclass(slots=True) decorator on a class that already defines __slots__, then a TypeError error is raised.

**Gold:** TypeError is raised.

**Cited passages:**

- `python.dataclasses.005` dataclasses.dataclass() (https://docs.python.org/3.14/library/dataclasses.html#dataclasses.dataclass)

> @dataclasses.dataclass(*, init=True, repr=True, eq=True, order=False, unsafe_hash=False, frozen=False, match_args=True, kw_only=False, slots=False, weakref_slot=False)
> 
> New in version 3.10:
> 
> - slots: If true (the default is `False`), __slots__ attribute
> will be generated and new class will be returned instead of the original one.
> If __slots__ is already defined in the class, then TypeError
> is raised.
> 
> Warning:
> Passing parameters to a base class __init_subclass__
> when using `slots=True` will result in a TypeError.
> Either use `__init_subclass__` with no parameters
> or use default values as a workaround.
> See 91126 for full details.
> 
> New in version 3.10:
> 
> Changed in version 3.11:
> If a field name is already included in the __slots__
> of a base class, it will not be included in the generated __slots__
> to prevent overriding them.
> Therefore, do not use __slots__ to retrieve the field names of a
> dataclass. Use fields instead.
> To be able to determine inherited slots,
> base class __slots__ may be any iterable, but not an iterator.
> 
> - weakref_slot: If true (the default is `False`), add a slot
> named "__weakref__", which is required to make an instance
> weakref-able.
> It is an error to specify `weakref_slot=True`
> without also specifying `slots=True`.
> 
> New in version 3.11:
> 
> `field`\s may optionally specify a default value, using normal
> Python syntax:
> 
> @dataclass
> class C:
>     a: int       # 'a' has no default value
>     b: int = 0   # assign a default value for 'b'

| claim | S / U / W | note |
|---|---|---|
|  |  |  |

Correct vs gold: ☐ yes ☐ partly ☐ no

## q06 (single_passage)

**Question:** When datetime.strptime() parses a string that lacks some components, where do the missing values come from?

**Answer:** When using datetime.strptime(), if a string lacks some components, those missing values come from the default value `1900-01-01T00:00:00.000`.

**Gold:** They come from the default value 1900-01-01T00:00:00.000.

**Cited passages:**

- `python.datetime.144` datetime --- Basic date and time types > strftime and strptime behavior > Technical detail (https://docs.python.org/3.14/library/datetime.html#technical-detail)

> datetime --- Basic date and time types > strftime and strptime behavior > Technical detail
> 
> Broadly speaking, `d.strftime(fmt)` acts like the time module's
> `time.strftime(fmt, d.timetuple())` although not all objects support a
> timetuple method.
> 
> For the datetime.strptime and date.strptime class methods,
> the default value is `1900-01-01T00:00:00.000`: any components not specified
> in the format string will be pulled from the default value.
> 
> Note:
> Format strings without separators can be ambiguous for parsing. For
> example, with `%Y%m%d`, the string `2026111` may be parsed either as
> `2026-11-01` or as `2026-01-11`.
> Use separators to ensure the input is parsed as intended.
> 
> Note:
> When used to parse partial dates lacking a year, datetime.strptime
> and date.strptime will raise when encountering February 29 because
> the default year of 1900 is not a leap year.  Always add a default leap
> year to partial date strings before parsing.
> 
> # doctest seems to turn the warning into an error which makes it
> # show up and require matching and prevents the actual interesting
> # exception from being raised.
> # Manually apply the catch_warnings context manager
> import warnings
> catch_warnings = warnings.catch_warnings()
> catch_warnings.__enter__()
> warnings.simplefilter("ignore")
> 
> catch_warnings.__exit__()
> 
> >>> import datetime as dt
> >>> value = "2/29"
> >>> dt.datetime.strptime(value, "%m/%d")
> Traceback (most recent call last):
> ...
> ValueError: day 29 must be in range 1..28 for month 2 in year 1900
> >>> dt.datetime.strptime(f"1904 {value}", "%Y %m/%d")
> datetime.datetime(1904, 2, 29, 0, 0)
> 
> Using `datetime.strptime(date_string, format)` is equivalent to:
> 
> datetime(*(time.strptime(date_string, format)[0:6]))

| claim | S / U / W | note |
|---|---|---|
|  |  |  |

Correct vs gold: ☐ yes ☐ partly ☐ no

## q07 (single_passage)

**Question:** Why does datetime.strptime() raise an error when I parse '02-29' with no year?

**Answer:** The code snippet provided shows that datetime.strptime() avoids a leap year bug by including the year in the date_string, like '02/29;1984'. If the year is omitted, datetime.strptime() will raise an error.

**Gold:** The default year 1900 is not a leap year, so February 29 is invalid; add a default leap year before parsing.

**Cited passages:**

- `python.datetime.065` datetime.datetime.strptime() (https://docs.python.org/3.14/library/datetime.html#datetime.datetime.strptime)

> datetime.datetime.strptime(date_string, format)
> 
> Return a datetime corresponding to date_string, parsed according to
> format.
> 
> If format does not contain microseconds or time zone information, this is equivalent to:
> 
> datetime(*(time.strptime(date_string, format)[0:6]))
> 
> ValueError is raised if the date_string and format
> can't be parsed by time.strptime or if it returns a value which isn't a
> time tuple.  See also strftime-strptime-behavior and
> datetime.fromisoformat.
> 
> Changed in version 3.13:
> 
> If format specifies a day of month without a year a
> DeprecationWarning is now emitted.  This is to avoid a quadrennial
> leap year bug in code seeking to parse only a month and day as the
> default year used in absence of one in the format is not a leap year.
> Such format values may raise an error as of Python 3.15.  The
> workaround is to always include a year in your format.  If parsing
> date_string values that do not have a year, explicitly add a year that
> is a leap year before parsing:
> 
> >>> import datetime as dt
> >>> date_string = "02/29"
> >>> when = dt.datetime.strptime(f"{date_string};1984", "%m/%d;%Y")  # Avoids leap year bug.
> >>> when.strftime("%B %d")  # doctest: +SKIP
> 'February 29'

| claim | S / U / W | note |
|---|---|---|
|  |  |  |

Correct vs gold: ☐ yes ☐ partly ☐ no

## q09 (single_passage)

**Question:** In FastAPI, why must the /users/me path operation be declared before /users/{user_id}?

**Answer:** In FastAPI, path operations are evaluated in order, so the path for `/users/me` must be declared before the path for `/users/{user_id}` to ensure that the correct path operation is matched first.

**Gold:** Path operations are evaluated in order; otherwise /users/{user_id} would also match /users/me with user_id='me'.

**Cited passages:**

- `fastapi.path-params.007` Path Parameters > Order matters (https://fastapi.tiangolo.com/tutorial/path-params/#order-matters)

> When creating *path operations*, you can find situations where you have a fixed path.
> 
> Like `/users/me`, let's say that it's to get data about the current user.
> 
> And then you can also have a path `/users/{user_id}` to get data about a specific user by some user ID.
> 
> Because *path operations* are evaluated in order, you need to make sure that the path for `/users/me` is declared before the one for `/users/{user_id}`:
> 
> Otherwise, the path for `/users/{user_id}` would match also for `/users/me`, "thinking" that it's receiving a parameter `user_id` with a value of `"me"`.
> 
> Similarly, you cannot redefine a path operation:
> 
> The first one will always be used since the path matches first.

| claim | S / U / W | note |
|---|---|---|
|  |  |  |

Correct vs gold: ☐ yes ☐ partly ☐ no

## q10 (table_lookup)

**Question:** Which strftime format directive gives the ISO 8601 week number, and which week is week 01?

**Answer:** The strftime format directive `%V` gives the ISO 8601 week number, and week 01 is the week containing Jan 4.

**Gold:** %V; Monday is the first day of the week and week 01 is the week containing Jan 4.

**Cited passages:**

- `python.datetime.142` datetime --- Basic date and time types > strftime and strptime behavior > strftime and strptime format codes (https://docs.python.org/3.14/library/datetime.html#strftime-and-strptime-format-codes)

> Several additional directives not required by the C89 standard are included for
> convenience. These parameters all correspond to ISO 8601 date values.
> Directive | Meaning | Example | Notes
> `%G` | ISO 8601 year with century representing the year that contains the greater part of the ISO week (`%V`). | 0001, 0002, ..., 2013, 2014, ..., 9998, 9999 | (8)
> `%u` | ISO 8601 weekday as a decimal number where 1 is Monday. | 1, 2, ..., 7
> `%V` | ISO 8601 week as a decimal number with Monday as the first day of the week. Week 01 is the week containing Jan 4. | 01, 02, ..., 53 | (8), (9)
> `%:z` | UTC offset in the form `±HH:MM[:SS[.ffffff]]` (empty string if the object is naive). | (empty), +00:00, -04:00, +10:30, +06:34:15, -03:07:12.345216 | (6)

| claim | S / U / W | note |
|---|---|---|
|  |  |  |

Correct vs gold: ☐ yes ☐ partly ☐ no

## q11 (table_lookup)

**Question:** What does the %f directive produce in strftime, and how many digits is it padded to?

**Answer:** The %f directive in strftime produces a Microsecond as a decimal number, and it is zero-padded to 6 digits.

**Gold:** Microsecond as a decimal number, zero-padded to 6 digits.

**Cited passages:**

- `python.datetime.139` datetime --- Basic date and time types > strftime and strptime behavior > strftime and strptime format codes (https://docs.python.org/3.14/library/datetime.html#strftime-and-strptime-format-codes)

> The following is a list of all the format codes that the 1989 C standard
> requires, and these work on all platforms with a standard C implementation.
> Directive | Meaning | Example | Notes
> `%a` | Weekday as locale's abbreviated name. | Sun, Mon, ..., Sat (en_US); So, Mo, ..., Sa (de_DE) | (1)
> `%A` | Weekday as locale's full name. | Sunday, Monday, ..., Saturday (en_US); Sonntag, Montag, ..., Samstag (de_DE) | (1)
> `%w` | Weekday as a decimal number, where 0 is Sunday and 6 is Saturday. | 0, 1, ..., 6
> `%d` | Day of the month as a zero-padded decimal number. | 01, 02, ..., 31 | (9)
> `%b` | Month as locale's abbreviated name. | Jan, Feb, ..., Dec (en_US); Jan, Feb, ..., Dez (de_DE) | (1)
> `%B` | Month as locale's full name. | January, February, ..., December (en_US); Januar, Februar, ..., Dezember (de_DE) | (1)
> `%m` | Month as a zero-padded decimal number. | 01, 02, ..., 12 | (9)
> `%y` | Year without century as a zero-padded decimal number. | 00, 01, ..., 99 | (9)
> `%Y` | Year with century as a decimal number. | 0001, 0002, ..., 2013, 2014, ..., 9998, 9999 | (2)
> `%H` | Hour (24-hour clock) as a zero-padded decimal number. | 00, 01, ..., 23 | (9)
> `%I` | Hour (12-hour clock) as a zero-padded decimal number. | 01, 02, ..., 12 | (9)
> `%p` | Locale's equivalent of either AM or PM. | AM, PM (en_US); am, pm (de_DE) | (1), (3)
> `%M` | Minute as a zero-padded decimal number. | 00, 01, ..., 59 | (9)
> `%S` | Second as a zero-padded decimal number. | 00, 01, ..., 59 | (4), (9)
> `%f` | Microsecond as a decimal number, zero-padded to 6 digits. | 000000, 000001, ..., 999999 | (5)
> `%z` | UTC offset in the form `±HHMM[SS[.ffffff]]` (empty string if the object is naive). | (empty), +0000, -0400, +1030, +063415, -030712.345216 | (6)

| claim | S / U / W | note |
|---|---|---|
|  |  |  |

Correct vs gold: ☐ yes ☐ partly ☐ no

## q16 (version_dependent)

**Question:** In the pinned Python docs, can Path.with_suffix() accept a single dot '.' as the suffix?

**Answer:** The pinned Python docs indicate that Path.with_suffix() accepts a single dot ('`.`') as a valid suffix, contrary to previous versions where it would raise a ValueError.

**Gold:** Yes in Python 3.14: a single dot is considered a valid suffix. In previous versions ValueError was raised.

**Cited passages:**

- `python.pathlib.034` pathlib.PurePath.with_suffix() (https://docs.python.org/3.14/library/pathlib.html#pathlib.PurePath.with_suffix)

> pathlib.PurePath.with_suffix(suffix)
> 
> Return a new path with the suffix changed.  If the original path
> doesn't have a suffix, the new suffix is appended instead.  If the
> suffix is an empty string, the original suffix is removed:
> 
> >>> p = PureWindowsPath('c:/Downloads/pathlib.tar.gz')
> >>> p.with_suffix('.bz2')
> PureWindowsPath('c:/Downloads/pathlib.tar.bz2')
> >>> p = PureWindowsPath('README')
> >>> p.with_suffix('.txt')
> PureWindowsPath('README.txt')
> >>> p = PureWindowsPath('README.txt')
> >>> p.with_suffix('')
> PureWindowsPath('README')
> 
> Changed in version 3.14:
> 
> A single dot ("`.`") is considered a valid suffix. In previous
> versions, ValueError is raised if a single dot is supplied.

| claim | S / U / W | note |
|---|---|---|
|  |  |  |

Correct vs gold: ☐ yes ☐ partly ☐ no

