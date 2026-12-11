function matlab_alarm_backup(port, mode, root, passive, activeLow, buzzerEnabled)
% MATLAB Support Package for Arduino Hardware required.
% Run from realtime directory: matlab_alarm_backup("COM4","demo")
% Monitoring: matlab_alarm_backup("COM4","live")
% Passive piezo: matlab_alarm_backup("COM4","live",[],true,false,true)
% Ctrl+C to stop. Do not run Python serial bridge at the same time.
if nargin<1 || isempty(port), port="COM4"; end
if nargin<2 || isempty(mode), mode="live"; end
if nargin<3 || isempty(root)
    root=fullfile(fileparts(fileparts(mfilename('fullpath'))),'integrated_ab_outputs');
end
if nargin<4, passive=false; end
if nargin<5, activeLow=false; end
if nargin<6, buzzerEnabled=true; end
a=arduino(port,'Uno');
pins={'D4','D5','D6','D7'};
for k=1:3, configurePin(a,pins{k},'DigitalOutput'); end
if ~passive, configurePin(a,'D7','DigitalOutput'); end
latched=false; pendingFolder=""; pendingId="";
last=[-1 -1 -1 -1]; start=tic;
cleanup=onCleanup(@finish); %#ok<NASGU>
if strcmpi(mode,'demo')
    seq='NSUFANU';
    for c=seq
        if c=='F',latched=true;elseif c=='A',latched=false;end
        if c=='A',c='U';end
        t=tic;
        while toc(t)<2.4, render(c);pause(.1);end
    end
    return
end
while true
    c='U'; s=[]; folder="";
    try
        d=dir(fullfile(root,'*','system_state.json'));
        if ~isempty(d)
            [~,idx]=sort({d.folder}); d=d(idx(end));
            folder=string(d.folder);
            s=jsondecode(fileread(fullfile(d.folder,d.name)));
            fresh=abs((now-d.datenum)*86400)<1.5;
            if isfield(s,'alarm_active') && s.alarm_active
                c='F';latched=true;pendingFolder=folder;
                pendingId=string(s.event_id);
            elseif fresh && isfield(s,'running') && s.running
                switch string(s.ai_state)
                    case "NORMAL",c='N';
                    case "SUSPECTED",c='S';
                    case "FALL",c='F';latched=true;
                end
            end
        end
    catch
        c='U';
    end
    if latched && c~='F' && strlength(pendingFolder)>0
        try
            lines=splitlines(string(fileread(fullfile(pendingFolder,'events.jsonl'))));
            for line=reshape(lines,1,[])
                if strlength(strtrim(line))==0,continue;end
                e=jsondecode(char(line));
                if strcmp(e.event,'ALARM_ACK') && isfield(e,'event_id') && strcmp(e.event_id,pendingId)
                    latched=false;pendingFolder="";pendingId="";break
                end
            end
        catch
        end
    end
    render(c);pause(.1);
end
    function render(c)
        sound=latched && mod(floor(toc(start)/.3),2)==0 && buzzerEnabled;
        v=[~latched && c=='N',~latched && (c=='S'||(c=='U'&&mod(floor(toc(start)/.5),2)==1)),latched,sound];
        for j=1:3
            if v(j)~=last(j),writeDigitalPin(a,pins{j},v(j));end
        end
        if passive
            if sound,playTone(a,'D7',2000,.10);end
        elseif v(4)~=last(4)
            writeDigitalPin(a,'D7',xor(logical(v(4)),logical(activeLow)));
        end
        last=v;
    end
    function finish()
        try
            writeDigitalPin(a,'D4',0);writeDigitalPin(a,'D5',~latched);
            writeDigitalPin(a,'D6',latched);
            if ~passive,writeDigitalPin(a,'D7',activeLow);end
        catch
        end
    end
end
