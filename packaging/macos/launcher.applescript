-- AIQ.app front end: Finder sends double-clicked / dropped files here as "open" events;
-- each one starts the AIQ window (Contents/Resources/aiq) with that file.
on run
	launchAiq("")
end run

on open theFiles
	repeat with f in theFiles
		launchAiq(POSIX path of f)
	end repeat
end open

on launchAiq(p)
	set bin to quoted form of (POSIX path of (path to me) & "Contents/Resources/aiq")
	if p is "" then
		do shell script bin & " > /dev/null 2>&1 &"
	else
		do shell script bin & " " & quoted form of p & " > /dev/null 2>&1 &"
	end if
end launchAiq
